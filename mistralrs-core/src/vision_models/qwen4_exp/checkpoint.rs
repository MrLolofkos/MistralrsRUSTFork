use anyhow::Result;

use crate::pipeline::{HostBacking, LayerResource, ResourceSource};

use super::config::Config;

const TEXT_ROOT: &str = "model.language_model";
const ALTERNATE_TEXT_ROOT: &str = "language_model.model";
pub(crate) const ALTERNATE_TEXT_EMBEDDING: &str = "language_model.model.embed_tokens.weight";

pub(crate) fn text_model_prefix(has_alternate_embedding: bool) -> &'static str {
    if has_alternate_embedding {
        ALTERNATE_TEXT_ROOT
    } else {
        TEXT_ROOT
    }
}

pub(crate) fn layer_resources(
    config: &str,
    source: ResourceSource<'_>,
) -> Result<Vec<LayerResource>> {
    let cfg: Config = serde_json::from_str(config)?;
    let ple = cfg.text_config.ple()?;
    let mut resources = Vec::new();
    if let Some(vb) = source.weights {
        let root = text_model_prefix(crate::layers::contains_tensor_or_uqff(
            vb,
            ALTERNATE_TEXT_EMBEDDING,
        ));
        if let Some(weights) = vb.weight_source() {
            for layer in 0..cfg.text_config.num_hidden_layers {
                let prefix = format!("{root}.layers.{layer}.mlp.experts");
                if let Some(device_bytes) = weights.file_backed_expert_size(&prefix)? {
                    resources.push(LayerResource {
                        name: prefix,
                        layer,
                        device_bytes,
                        host_backing: Some(HostBacking::FileMapped),
                    });
                }
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = ple;
    #[cfg(feature = "cuda")]
    if let Some(ple) = ple {
        let archive = source.gguf();
        let raw = if archive.is_none() {
            source.safetensors()?
        } else {
            None
        };
        let root = text_model_prefix({
            source.weights.is_some_and(|vb| {
                crate::layers::contains_tensor_or_uqff(vb, ALTERNATE_TEXT_EMBEDDING)
            }) || raw
                .as_ref()
                .is_some_and(|raw| raw.get(ALTERNATE_TEXT_EMBEDDING).is_ok())
        });
        let prefix = format!(
            "{root}.layers.{}.ple.ple_embedding.ngram_embedding",
            ple.layer_idx
        );
        if source.weights.is_none() && source.paths.is_empty() {
            resources.push(LayerResource {
                name: prefix,
                layer: ple.layer_idx,
                device_bytes: super::ple::planned_resident_table_bytes(&cfg.text_config, &ple),
                host_backing: None,
            });
        } else {
            let table = super::ple::table_source(raw, archive, &prefix, ple.head_dim())?;
            let metadata = table.metadata();
            let host_backing = match metadata.host_backing {
                mistralrs_quant::embedding::EmbeddingBacking::Owned => HostBacking::Owned,
                mistralrs_quant::embedding::EmbeddingBacking::FileMapped => HostBacking::FileMapped,
            };
            resources.push(LayerResource {
                name: prefix,
                layer: ple.layer_idx,
                device_bytes: metadata.device_bytes,
                host_backing: Some(host_backing),
            });
        }
    }
    Ok(resources)
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use candle_core::{DType, Device, Tensor};
    use mistralrs_quant::{QuantMethod, QuantizedWeightSource, Shard, ShardedSafeTensors};

    use super::*;
    use crate::pipeline::{
        AutoDeviceMapQuantization, AutoMultimodalLoader, DeviceMappedModelLoader,
    };

    const EXPERT_BYTES: usize = 3 * 8 * 16 * 8 * 4;

    #[derive(Clone, Copy)]
    struct DenseSource {
        alternate: bool,
    }

    impl QuantizedWeightSource for DenseSource {
        fn contains(&self, name: &str) -> bool {
            (self.alternate && name == ALTERNATE_TEXT_EMBEDDING)
                || [".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"]
                    .iter()
                    .any(|suffix| name.ends_with(*suffix))
        }

        fn load_linear(
            &self,
            _: &str,
            _: &Device,
            _: Shard,
        ) -> candle_core::Result<Option<Arc<dyn QuantMethod>>> {
            Ok(None)
        }

        fn load_optional_tensor(&self, _: &str, _: &Device) -> candle_core::Result<Option<Tensor>> {
            Ok(None)
        }

        fn shard_alignment(&self, _: &str) -> candle_core::Result<usize> {
            Ok(1)
        }

        fn pack_factor(&self, _: DType) -> candle_core::Result<usize> {
            Ok(1)
        }

        fn pack_factor_for(&self, _: &str, _: DType) -> candle_core::Result<Option<usize>> {
            Ok(Some(1))
        }
    }

    struct FileSource {
        dense: DenseSource,
        fail: bool,
    }

    impl QuantizedWeightSource for FileSource {
        fn contains(&self, name: &str) -> bool {
            self.dense.contains(name)
        }

        fn load_linear(
            &self,
            key: &str,
            device: &Device,
            shard: Shard,
        ) -> candle_core::Result<Option<Arc<dyn QuantMethod>>> {
            self.dense.load_linear(key, device, shard)
        }

        fn load_optional_tensor(
            &self,
            name: &str,
            device: &Device,
        ) -> candle_core::Result<Option<Tensor>> {
            self.dense.load_optional_tensor(name, device)
        }

        fn shard_alignment(&self, key: &str) -> candle_core::Result<usize> {
            self.dense.shard_alignment(key)
        }

        fn pack_factor(&self, dtype: DType) -> candle_core::Result<usize> {
            self.dense.pack_factor(dtype)
        }

        fn pack_factor_for(&self, key: &str, dtype: DType) -> candle_core::Result<Option<usize>> {
            self.dense.pack_factor_for(key, dtype)
        }

        fn file_backed_expert_size(&self, prefix: &str) -> candle_core::Result<Option<usize>> {
            let root = text_model_prefix(self.dense.alternate);
            if prefix != format!("{root}.layers.0.mlp.experts") {
                return Ok(None);
            }
            if self.fail {
                candle_core::bail!("invalid expert storage");
            }
            Ok(Some(EXPERT_BYTES))
        }
    }

    fn config() -> String {
        serde_json::json!({
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "image_token_id": 1,
            "video_token_id": 2,
            "vision_start_token_id": 3,
            "vision_end_token_id": 4,
            "text_config": {
                "head_dim": 8,
                "vocab_size": 64,
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "hidden_act": "silu",
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [1, 1, 2]
                },
                "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 4,
                "num_experts": 8,
                "num_experts_per_tok": 8,
                "layer_types": ["full_attention", "full_attention"],
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 1,
                "hc_lowrank": 4
            }
        })
        .to_string()
    }

    #[test]
    fn expert_resource_restores_excluded_layer_bytes_once() -> Result<()> {
        let config = config();
        for alternate in [false, true] {
            let dense = DenseSource { alternate };
            let root = text_model_prefix(alternate);
            let prefix = format!("{root}.layers.0.mlp.experts");
            assert_eq!(dense.file_backed_expert_size(&prefix)?, None);
            let dense_sizing = AutoDeviceMapQuantization::weight_source(&dense);
            let original = AutoMultimodalLoader.layer_sizes_in_bytes_with_quantization(
                &config,
                DType::F32,
                1,
                Some(&dense_sizing),
                None,
            )?;
            let source = Arc::new(FileSource { dense, fail: false });
            let sizing = AutoDeviceMapQuantization::weight_source(source.as_ref());
            let mut planned = AutoMultimodalLoader.layer_sizes_in_bytes_with_quantization(
                &config,
                DType::F32,
                1,
                Some(&sizing),
                None,
            )?;
            assert_eq!(planned[0] + EXPERT_BYTES, original[0]);
            assert_eq!(planned[1], original[1]);
            let vb =
                ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                    .with_weight_source(source);
            let resources = layer_resources(
                &config,
                ResourceSource {
                    weights: Some(&vb),
                    paths: &[],
                },
            )?;
            assert_eq!(
                resources,
                vec![LayerResource {
                    name: prefix,
                    layer: 0,
                    device_bytes: EXPERT_BYTES,
                    host_backing: Some(HostBacking::FileMapped),
                }]
            );
            let total = planned.iter().sum();
            let total =
                crate::pipeline::add_resource_bytes(&mut planned, total, &resources)?;
            assert_eq!(planned, original);
            assert_eq!(total, original.iter().sum::<usize>());
            let vb =
                ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                    .with_weight_source(Arc::new(dense));
            assert!(layer_resources(
                &config,
                ResourceSource {
                    weights: Some(&vb),
                    paths: &[]
                }
            )?
            .is_empty());
        }
        Ok(())
    }

    #[test]
    fn expert_capability_errors_reach_resource_and_layer_planning() -> Result<()> {
        let config = config();
        let source = Arc::new(FileSource {
            dense: DenseSource { alternate: false },
            fail: true,
        });
        let sizing = AutoDeviceMapQuantization::weight_source(source.as_ref());
        assert!(AutoMultimodalLoader
            .layer_sizes_in_bytes_with_quantization(&config, DType::F32, 1, Some(&sizing), None,)
            .is_err());
        let vb =
            ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                .with_weight_source(source);
        assert!(layer_resources(
            &config,
            ResourceSource {
                weights: Some(&vb),
                paths: &[]
            }
        )
        .is_err());
        Ok(())
    }
}
