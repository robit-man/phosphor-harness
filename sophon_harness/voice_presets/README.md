# Omni voice reference provenance

Omni Female and Omni Male use the Qwen Omni Adapters indicator presets at
commit `95aca35c8922af866cabdc7f96a5ea1033b8d310`.

| Preset | Source in Qwen Omni Adapters | Source SHA-256 |
| --- | --- | --- |
| Omni Female | `portal/voices/female_voice.wav` | `f799cf200b37704a68f725fb8d72529f0c3c5cafb93d2f6c8c054ac278032b4d` |
| Omni Male | `portal/voices/default_voice.wav` | `79f6cd76dfe2f5cb6e2f217d1e03020cb8d75b8b49a3dc617e6bfa41ea49f61e` |

The Female source is 1.493 seconds. Repeat its original 16 kHz mono samples
four times to fill the 216-frame Sophon prompt. Cap the 13.009-second Male
source at 12 seconds, as the original frontend does. Use the original Sophon
speech tokenizer, CAM++ encoder and E2 adapter, with the model pins in
`sources.lock.json` and `sophon_harness/voice_enrollment.py`.

These assets contain only the baked acoustic conditioning. Keep imported
references and user voice profiles in device state.
