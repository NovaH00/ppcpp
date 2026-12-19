# PP-OCRv6 ID <-> Character Mapping

## Summary

The ID-to-character and character-to-ID mapping is not embedded in the ONNX model. It is loaded from a separate `inference.yml` file included in the PaddleOCR/PaddleX model package.

`main.py` uses:

```python
TextRecognition(model_name="PP-OCRv6_medium_rec", engine="onnxruntime")
```

This downloads the official model repo:

- Hugging Face repo: `PaddlePaddle/PP-OCRv6_medium_rec_onnx`
- `inference.onnx` (76,554,979 bytes; identical in size/content to the local `model.onnx`)
- `inference.yml`

PaddleX caches the downloaded package under:

```text
~/.paddlex/official_models/PP-OCRv6_medium_rec_onnx/
```

The ONNX graph has no embedded labels; `metadata_props` is empty. The mapping comes from `PostProcess.character_dict` in `inference.yml`.

## Dictionary file format

`inference.yml` contains:

```yaml
PostProcess:
  name: CTCLabelDecode
  character_dict:
  - '!'
  - '"'
  - '#'
  ...
```

`character_dict` has 18,708 characters.

## How the mapping is constructed

Relevant code:

- `paddlex/inference/models/text_recognition/predictor.py`
  - `build_postprocess()` calls `CTCLabelDecode(character_list=kwargs.get("character_dict"))`
- `paddlex/inference/models/text_recognition/processors.py`
  - `BaseRecLabelDecode.__init__()` appends `" "` because `use_space_char=True` by default
  - `CTCLabelDecode.add_special_char()` prepends `"blank"`
  - Builds `self.dict[char] = i` for character-to-ID
  - Builds `self.character = list` for ID-to-character

The final alphabet is:

```text
["blank"] + character_dict + [" "]
```

Size:

```text
1 + 18708 + 1 = 18710
```

This matches the model output dimension of 18,710.

## Exact mapping

| Model output ID | Character |
|---|---|
| `0` | blank / CTC padding |
| `1 .. 18708` | `character_dict[id - 1]` |
| `18709` | space (`" "`) |

### Character -> ID

```text
blank        -> 0
character_dict[k] -> k + 1
space        -> 18709
```

Examples:

| Character | Model ID | `character_dict` index |
|---|---:|---:|
| `!` | 1 | 0 |
| `0` | 33 | 32 |
| `A` | 43 | 42 |
| `a` | 69 | 68 |
| `中` | 2129 | 2128 |
| space | 18709 | N/A |
| blank | 0 | N/A |

### ID -> Character

| Model ID | Character |
|---:|---|
| 0 | blank |
| 1 | `!` |
| 33 | `0` |
| 69 | `a` |
| 2129 | `中` |
| 18709 | space |

## Decoding

The recognizer outputs logits with shape `[..., 18710]`. PaddleX:

1. Takes `argmax` over the last dimension to get IDs.
2. Applies CTC decoding:
   - drops blank IDs (`0`)
   - collapses consecutive duplicate IDs

This produces the final recognized text and confidence score.

## Caveat about Ultralytics

Ultralytics' `TextRecognizer` expects the ONNX metadata key `"character"` to contain the alphabet:

```python
alphabet = self.backend.metadata["character"]
self.characters = ["", *alphabet.split("\n"), " "]
```

The local `model.onnx` has no metadata, so the Ultralytics recognizer would not get the mapping from it directly. It requires an Ultralytics-exported ONNX with embedded `character` metadata, or a separate `inference.yml` as PaddleX uses.

## C++ implementation (ppcpp)

`ppcpp::PPOCRv6TextRecognition` loads the charset from
`PostProcess.character_dict` in `inference.yml`, prepends the blank token at ID
0, and appends a space token when `use_space_char` is true (default). The
mapping is exposed via `id_to_label(int)` and `label_to_id(const std::string&)`;
CTC greedy decoding is implemented in `src/text_recognition/src/pp_ocrv6.cpp`.
