use std::cell::RefCell;
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};

use super::archive::{GgufArchive, GgufEndian};
use super::direct_io::{DirectIoRequest, DirectNvmeReader};
use crate::embedding::{EmbeddingOutput, EmbeddingTable, MappedRows, MappedShard, RowCodec};

/// Tables at or above 2 GiB (e.g. 20.3 GiB Qwen4 PLE n-gram table) bypass OS mmap via
/// `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` IOCP Direct NVMe so they NEVER pollute
/// Windows Standby/Working Set and leave 100% of host DDR4 free for hot MoE experts!
const DIRECT_NVME_TABLE_MIN_BYTES: usize = 2usize << 30;

thread_local! {
    static PLE_DIRECT_RAW_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A GGUF matrix read as embedding rows straight from the archive mapping or Direct NVMe IOCP.
pub struct GgufEmbedding {
    archive: Arc<GgufArchive>,
    name: String,
    rows: usize,
    columns: usize,
    codec: RowCodec,
    direct_nvme: Option<(Arc<DirectNvmeReader>, u64)>,
}

impl GgufEmbedding {
    pub fn new(archive: Arc<GgufArchive>, name: &str) -> Result<Self> {
        let info = archive.tensor_info(name)?;
        if archive.shards()[info.shard_index()].endian() != GgufEndian::Little {
            candle_core::bail!("big-endian GGUF tensor loading is not supported");
        }
        let &[rows, columns] = info.shape() else {
            candle_core::bail!("GGUF embedding {name} must be a matrix");
        };
        if columns == 0 {
            candle_core::bail!("GGUF embedding {name} must have a nonzero row width");
        }
        let codec = RowCodec::from_gguf_id(info.dtype().raw())?;
        if !columns.is_multiple_of(codec.block_columns()) {
            candle_core::bail!(
                "GGUF embedding {name} row width must be a multiple of {}",
                codec.block_columns()
            );
        }

        let total_bytes = rows.saturating_mul(codec.row_bytes(columns));
        let want_direct_nvme = std::env::var("MISTRALRS_PLE_DIRECT_NVME")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let direct_nvme = if want_direct_nvme && total_bytes >= DIRECT_NVME_TABLE_MIN_BYTES {
            if let Some(range) = info.data_range() {
                let shard = &archive.shards()[info.shard_index()];
                match DirectNvmeReader::open(shard.path()) {
                    Ok(reader) => {
                        tracing::info!(
                            "GgufEmbedding `{name}` ({:.2} GiB): enabled Direct NVMe IOCP (FILE_FLAG_NO_BUFFERING, sector={}B) — 0 RAM Working Set pollution!",
                            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            reader.sector_size(),
                        );
                        Some((Arc::new(reader), range.start as u64))
                    }
                    Err(err) => {
                        tracing::warn!(
                            "GgufEmbedding `{name}`: DirectNvmeReader::open failed ({err}); falling back to mmap"
                        );
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            archive,
            name: name.to_owned(),
            rows,
            columns,
            codec,
            direct_nvme,
        })
    }

    pub fn uses_direct_nvme(&self) -> bool {
        self.direct_nvme.is_some()
    }

    /// Reads `ids` in parallel via Direct NVMe IOCP (`FILE_FLAG_NO_BUFFERING`, QD=64) and decodes
    /// directly into a CPU `[ids.len(), columns]` tensor without touching a single OS mmap page.
    pub fn try_gather_direct_nvme(
        &self,
        ids: &[u64],
        out: EmbeddingOutput,
    ) -> Result<Option<Tensor>> {
        let Some((reader, base_offset)) = &self.direct_nvme else {
            return Ok(None);
        };
        if ids.is_empty() {
            let empty = Tensor::zeros((0, self.columns), out.dtype, &Device::Cpu)?;
            return Ok(Some(empty));
        }
        for &row in ids {
            if (row as usize) >= self.rows {
                candle_core::bail!("embedding row {row} is outside {} rows", self.rows);
            }
        }
        let row_bytes = self.row_bytes();
        let total_raw = ids.len() * row_bytes;
        let multiplier = out.multiplier();
        let mut values = vec![0f32; ids.len() * self.columns];

        PLE_DIRECT_RAW_BUF.with(|cell| -> Result<()> {
            let mut raw = cell.borrow_mut();
            if raw.len() < total_raw {
                raw.resize(total_raw, 0);
            }
            let raw_slice = &mut raw[..total_raw];
            let mut reqs: Vec<DirectIoRequest<'_>> = Vec::with_capacity(ids.len());
            for (dst_chunk, &row) in raw_slice.chunks_exact_mut(row_bytes).zip(ids.iter()) {
                reqs.push(DirectIoRequest {
                    offset: *base_offset + row * (row_bytes as u64),
                    dst: dst_chunk,
                });
            }
            reader
                .read_batch_async(&mut reqs)
                .map_err(candle_core::Error::wrap)?;

            for (dst, src) in values
                .chunks_exact_mut(self.columns)
                .zip(raw_slice.chunks_exact(row_bytes))
            {
                self.codec.decode_row(src, &[], &[], dst);
                if multiplier != 1.0 {
                    for v in dst.iter_mut() {
                        *v *= multiplier;
                    }
                }
            }
            Ok(())
        })?;

        let tensor = Tensor::from_vec(values, (ids.len(), self.columns), &Device::Cpu)?;
        let tensor = if out.dtype == DType::F32 {
            tensor
        } else {
            tensor.to_dtype(out.dtype)?
        };
        Ok(Some(tensor))
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn codec(&self) -> RowCodec {
        self.codec
    }

    pub fn row_bytes(&self) -> usize {
        self.codec.row_bytes(self.columns)
    }

    pub fn bytes(&self) -> Result<&[u8]> {
        Ok(self.archive.tensor_data(&self.name)?.bytes())
    }

    /// Rows read in place from the archive mapping, which the result keeps alive.
    pub fn mapped_rows(&self) -> Result<MappedRows> {
        let shard = MappedShard {
            data: self.bytes()?.as_ptr(),
            scales: std::ptr::null(),
            first_row: 0,
            rows: self.rows,
        };
        Ok(unsafe { MappedRows::new(vec![shard], self.archive.clone()) })
    }

    /// Dense GGUF rows are read as whole elements, so a mapping must keep that alignment.
    pub fn mapped_gather_aligned(&self) -> Result<bool> {
        let alignment = match self.codec {
            RowCodec::Dense(dtype) => dtype.size_in_bytes(),
            _ => DType::U8.size_in_bytes(),
        };
        Ok(self.bytes()?.as_ptr().align_offset(alignment) == 0)
    }

    /// The table over a device copy of the archive bytes, `[rows, row_bytes]` U8.
    pub fn resident<'a>(&self, data: &'a Tensor) -> EmbeddingTable<'a> {
        EmbeddingTable::new(self.codec, self.rows, self.columns, data)
    }

    pub fn mapped<'a>(&self, rows: &'a MappedRows) -> EmbeddingTable<'a> {
        EmbeddingTable::mapped(self.codec, self.columns, rows)
    }
}
