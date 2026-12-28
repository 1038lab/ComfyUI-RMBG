<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/RMBG-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/RMBG.svg" />
  <img src="assets/RMBG.svg" alt="ComfyUI-RMBG Logo" width="120" />
</picture>

# **ComfyUI-RMBG**

<p>
  <a href="https://github.com/1038lab/ComfyUI-RMBG/stargazers"><img src="https://img.shields.io/github/stars/1038lab/ComfyUI-RMBG?style=flat&logo=github&color=181717" alt="GitHub Stars" /></a>
    <a href="https://huggingface.co/1038lab"><img src="https://img.shields.io/badge/Hugging%20Face-1038lab-FFD21E?style=flat&logo=huggingface&logoColor=FFD21E" alt="Hugging Face" /></a>
  <a href="https://www.youtube.com/@Ai-Lab-1038"><img src="https://img.shields.io/badge/YouTube-%40Ai--Lab--1038-FF0000?style=flat&logo=youtube&logoColor=white" alt="YouTube" /></a>
  <a href="https://x.com/1038lab"><img src="https://img.shields.io/badge/-%401038lab-181717?style=flat&logo=x&logoColor=white" alt="X" /></a>
  <a href="https://registry.comfy.org/publishers/ailab/nodes/comfyui-rmbg"><img src="https://img.shields.io/badge/Comfy%20Registry-ComfyUI--RMBG-0066FF?style=flat" alt="Comfy Registry" /></a>
  <a href="https://github.com/1038lab/ComfyUI-RMBG/blob/main/LICENSE"><img src="https://img.shields.io/github/license/1038lab/ComfyUI-RMBG?style=flat&color=blue" alt="License" /></a>
</p>

</div>

A sophisticated ComfyUI custom node engineered for advanced image background removal and precise segmentation of objects, faces, clothing, and fashion elements. This tool leverages a diverse array of models, including AlphaAnything, RMBG-3.0, RMBG-2.0, VRMBG-3.0, MultiMatte, FeyNoBg, Finegrain Box Segmenter, INSPYRENET, BEN, BEN2, BEN3, BiRefNet, BiRefNet V2, Lucida, SDMatte, SAM, SAM2, SAM3, Florence-2, YOLOv8/YOLO11, Big-Lama, and GroundingDINO, while also incorporating real-time background replacement, instant VRAM unloading, and enhanced edge detection for improved accuracy.

## News & Updates
- **2026/12/16**: Update ComfyUI-RMBG to **v3.6.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v360-20261216) )

![BiRefNet V2](example_workflows/BiRefNet_V2.jpg)
  - Added `BiRefNet V2 (RMBG)` ([README Details](#birefnet-v2) | [Workflow](example_workflows/BiRefNet_V2.json)) with 4 specialized checkpoints (`DIS5K`, `Lite-DIS5K`, `HRSOD`, `COD`) and native ComfyUI acceleration.
  - Fixed RGBA transparent comparison in `Image Compare (RMBG)` nodes (see [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v360-20261216) for full details).

- **2026/12/07**: Update ComfyUI-RMBG to **v3.5.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v350-20261207) )

![AlphaAnything](https://github.com/user-attachments/assets/3ee86562-0d9d-4e36-bc62-d2f414944cf5)
  - Added `AlphaAnything (RMBG)` ([README Details](#alphaanything) | [FLUX.2 Workflow](example_workflows/AlphaAnything_FLUX2_Klein_I2RGBA.json) | [Qwen-Edit Workflow](example_workflows/AlphaAnything_Qwen_Edit_I2RGBA.json)) — extract translucent foregrounds (glass, hair, fur, smoke) or clean background layers from photos (`i2rgba`), or generate transparent PNG assets directly from text (`t2rgba`), with 4 model options across FLUX.2 Klein 9B (fast 4-step) and Qwen-Image (Apache-2.0 commercial-friendly).
  - Synchronized 7-language UI translations across all 50 nodes.
  - **BEN3 Model Support (`RMBG`)**: Added `BEN3` ([1038lab/BEN3](https://huggingface.co/1038lab/BEN3))

![BEN3](https://github.com/user-attachments/assets/56bad1de-3373-43b7-9482-e1c6df7a8c77)



- **2026/11/23**: Update ComfyUI-RMBG to **v3.4.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v340-20261123) )

![RMBG_V3](example_workflows/RMBG_V3.jpg)
  - Added `RMBG-3.0 (RMBG)` for studio-grade soft transparency on fine hair, fur, glass, and cluttered backgrounds using ComfyUI's native model loaders ([Workflow](example_workflows/RMBG_V3.json)).

  ![MultiMatte](example_workflows/MultiMatte.jpg)
  - Added `MultiMatte (RMBG)` for prompt-guided soft alpha cutouts — extract any specific object or leave blank for automatic subject cutout with zero extra dependencies ([Workflow](example_workflows/MultiMatte.json)).
  - Synchronized 7-language UI translations across all 49 nodes.

- **2026/11/16**: Update ComfyUI-RMBG to **v3.3.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v331-20261116) )
- **2026/10/20**: Update ComfyUI-RMBG to **v3.3.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v330-20261020) )
  - Added Canvas (RMBG) interactive multi-layer compositing studio with aspect-locked transform gizmos and dynamic layer slots.
  - Added VRMBG (Video Background Removal) node for flicker-free sequential video matting.
  - Added FeyNoBg (Ultra-Fine Matting) node with deepened Swin-L architecture for fine hairs and semi-transparent subjects.
  - Added Finegrain Box Segmenter node for 1024px box-promptable matting compatible with Florence-2 and YOLO bounding boxes.
  - Overhauled YOLO Segmentation with YOLO26-seg & YOLO11-seg, native RGBA cutout, and collapsible advanced options drawer.
  - Rebuilt Florence-2 on a native local PyTorch architecture (100% offline, zero remote code vulnerabilities, removed matplotlib).
  - Native FP16 acceleration for RMBG-2.0 and BiRefNet with automatic intermediate VRAM clearing.
- **2026/09/30**: Update ComfyUI-RMBG to **v3.2.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v320-20260930) )
  ![v2.9.4_sam3](https://github.com/user-attachments/assets/9b165789-a291-4df0-a147-67cca8011262)
  - Upgraded to new `SAM3 Multiplex` segmentation node with native `safetensors` support (`sam3.safetensors`, `sam3.1_multiplex_fp16.safetensors`)
  - Added `unload_model` toggle across all nodes for instant GPU VRAM release
  - Added New `Resolution Selector` & `Image Compare` nodes
  - Added native Apple Silicon (MPS) GPU acceleration for macOS
  - Optimized ComfyUI startup time from ~15s to <0.1s
  - Full compatibility fixes for `transformers >= 5.0.0`
- **2026/07/21**: Update ComfyUI-RMBG to **v3.1.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v310-20260721) )
![V3 1 0_nodes](https://github.com/user-attachments/assets/b11bb478-1a89-4d05-bd60-a50c9ebd2bbf)
  - Added `Lucida` model to BiRefNet node — BiRefNet fine-tune for transparent objects, camouflage, text/logos, glow/VFX, and illustrations)
  - Added `sensitivity` parameter to BiRefNet node
- **2026/01/01**: Update ComfyUI-RMBG to **v3.0.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v300-20260101) )
![V3 0 0_nodes](example_workflows/V3.0.0_nodes.jpg)
- **2025/12/09**: Update ComfyUI-RMBG to **v2.9.6** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v296-20251209) )
![v2.9.6_Image Compare](https://github.com/user-attachments/assets/e4ee824d-207e-4f46-b2db-0110e99c84c7)
- **2025/11/25**: Update ComfyUI-RMBG to **v2.9.5** SAM3 Segmentaion bug fixed( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v295-20251015) )  
- **2025/11/24**: Update ComfyUI-RMBG to **v2.9.4** SAM3 Segmentaion ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v294-20251024) )
![v2.9.4_sam3](https://github.com/user-attachments/assets/70409f85-8814-47c4-8679-1e2389e5c78a)
- **2025/10/05**: Update ComfyUI-RMBG to **v2.9.3** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v293-20251005) )
![v2.9._color](https://github.com/user-attachments/assets/422a7ad2-1522-4ea4-98d4-34fe1989f4e8)  
- **2025/09/30**: Update ComfyUI-RMBG to **v2.9.2** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v292-20250930) )
- Add new BiRefNet_toonOut Model 
![v2.9.2_BiRefNet_toonOut](https://github.com/user-attachments/assets/c5c2387a-7d55-4b8c-b284-1b7534f5dd5e)
- Updated Imagestitch
![v2.9.2_imagestitch](https://github.com/user-attachments/assets/07bd919e-3ddf-4526-af6a-e4fa3e9f69ab)

- **2025/09/12**: Update ComfyUI-RMBG to **v2.9.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v291-20250912) )
![v2.9.1](https://github.com/user-attachments/assets/9b6c3e6c-5866-4807-91ba-669eb7efc52b)
- **2025/08/18**: Update ComfyUI-RMBG to **v2.9.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v290-20250818) )
![v2 9 0](https://github.com/user-attachments/assets/de4398ab-ce3c-4c3e-af0b-d82c2a8c8481)
  - Added `SDMatte Matting` node

- **2025/08/11**: Update ComfyUI-RMBG to **v2.8.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v280-20250811) )
![v2 8 0](https://github.com/user-attachments/assets/16c5a67c-1aec-4def-9aa2-db9dcf2354a8)

  - Added `SAM2Segment` node for text-prompted segmentation with the latest Facebook Research SAM2 technology.
  - Enhanced color widget support across all nodes
  
- **2025/08/06**: Update ComfyUI-RMBG to **v2.7.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v271-20250806) )
![v2.7.0_ImageStitch](https://github.com/user-attachments/assets/3f31fe25-a453-4f86-bf3d-dc12a8affd39)

  - Enhanced LoadImage into three distinct nodes to meet different needs, all supporting direct image loading from local paths or URLs
  - Completely redesigned ImageStitch node compatible with ComfyUI's native functionality
  - Fixed background color handling issues reported by users

- **2025/07/15**: Update ComfyUI-RMBG to **v2.6.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v260-20250715) )

![ReferenceLatentMaskr](https://github.com/user-attachments/assets/756641b7-0833-4fe0-b32f-2b848a14574e)

  - Added `Kontext Refence latent Mask` node, Which uses a reference latent and mask for precise region conditioning.

- **2025/07/11**: Update ComfyUI-RMBG to **v2.5.2** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v252-20250711) )

![V 2 5 2](https://github.com/user-attachments/assets/4b41887a-0d8a-4a5a-9128-1e866f410b60)

- **2025/07/07**: Update ComfyUI-RMBG to **v2.5.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v251-20050707) )

- **2025/07/01**: Update ComfyUI-RMBG to **v2.5.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v250-20250701) )

![mask_overlay](https://github.com/user-attachments/assets/d82abb5a-9702-4d21-a5cf-e6776c7b4c06)

  - Added `MaskOverlay`, `ObjectRemover`, `ImageMaskResize` new nodes.
  - Added 2 BiRefNet models: `BiRefNet_lite-matting` and `BiRefNet_dynamic`
  - Added batch image support for `Segment_v1` and `Segment_V2` nodes
    
- **2025/06/01**: Update ComfyUI-RMBG to **v2.4.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v240-20250601) )
![ComfyUI-RMBG_V2 4 0 new nodes](https://github.com/user-attachments/assets/7ab023e7-70b4-4b97-910a-e608c03841cf)
  - Added `CropObject`, `ImageCompare`, `ColorInput` nodes and new Segment V2 (see update.md for details)
- **2025/05/15**: Update ComfyUI-RMBG to **v2.3.2** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v232-20250515) )
![v 2 3 2](https://github.com/user-attachments/assets/fc852183-6796-4ef7-a41a-499dbe6a4519)
- **2025/05/02**: Update ComfyUI-RMBG to **v2.3.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v231-20250502) )
- **2025/05/01**: Update ComfyUI-RMBG to **v2.3.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v230-20250501) )
![v2 3 0_node](https://github.com/user-attachments/assets/f53be704-bb53-4fdf-9e7f-fad00dcd5add)
  - Added new nodes: IC-LoRA Concat, Image Crop
  - Added resizing options for Load Image: Longest Side, Shortest Side, Width, and Height, enhancing flexibility.
- **2025/04/05**: Update ComfyUI-RMBG to **v2.2.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v221-20250405) )
- **2025/04/05**: Update ComfyUI-RMBG to **v2.2.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v220-20250405) )
![Comfyu-rmbg_v2 2 1_node_sample](https://github.com/user-attachments/assets/68f4233c-b992-473e-aa30-ca32086f5221)
  - Added new nodes: Image Combiner, Image Stitch, Image/Mask Converter, Mask Enhancer, Mask Combiner, and Mask Extractor
  - Fixed compatibility issues with transformers v4.49+
  - Fixed i18n translation errors
  - Added mask image output to segment nodes

- **2025/03/21**: Update ComfyUI-RMBG to **v2.1.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v211-20250321) )
  - Enhanced compatibility with Transformers

- **2025/03/19**: Update ComfyUI-RMBG to **v2.1.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v210-20250319) )
  - Integrated internationalization (i18n) support for multiple languages.
  - Improved user interface for dynamic language switching.
  - Enhanced accessibility for non-English speaking users with fully translatable features.

https://github.com/user-attachments/assets/7faa00d3-bbe2-42b8-95ed-2c830a1ff04f

- **2025/03/13**: Update ComfyUI-RMBG to **v2.0.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v200-20250313) )
![image_mask_preview](https://github.com/user-attachments/assets/5e2b2679-4b63-4db1-a6c1-3b26b6f97df3)

  - Added Image and Mask Tools improved functionality.
  - Enhanced code structure and documentation for better usability.
  - Introduced a new category path: `🧪AILab/🛠️UTIL/🖼️IMAGE`.

- **2025/02/24**: Update ComfyUI-RMBG to **v1.9.3** Clean up the code and fix the issue ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v193-20250224) )

- **2025/02/21**: Update ComfyUI-RMBG to **v1.9.2** with Fast Foreground Color Estimation ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v192-20250221) )
![RMBG_V1 9 2](https://github.com/user-attachments/assets/aaf51bff-931b-47ef-b20b-0dabddc49873)
  - Added new foreground refinement feature for better transparency handling
  - Improved edge quality and detail preservation
  - Enhanced memory optimization

- **2025/02/20**: Update ComfyUI-RMBG to **v1.9.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v191-20250220) )
  - Changed repository for model management to the new repository and Reorganized models files structure for better maintainability.

- **2025/02/19**: Update ComfyUI-RMBG to **v1.9.0** with BiRefNet model improvements ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v190-20250219) )
![rmbg_v1 9 0](https://github.com/user-attachments/assets/a7649781-42c9-4af4-94c7-6841e9395f5a)
  - Enhanced BiRefNet model performance and stability
  - Improved memory management for large images

- **2025/02/07**: Update ComfyUI-RMBG to **v1.8.0** with new BiRefNet-HR model ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v180-20250207) )
![RMBG-v1 8 0](https://github.com/user-attachments/assets/d4a1309c-a635-443a-97b5-2639fb48c27a)

  - Added a new custom node for BiRefNet-HR model.
  - Support high resolution image processing (up to 2048x2048)

- **2025/02/04**: Update ComfyUI-RMBG to **v1.7.0** with new BEN2 model ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v170-20250205) )
![rmbg_v1 7 0](https://github.com/user-attachments/assets/22053105-f3db-4e24-be66-ae0ad2cc248e)

  - Added a new custom node for BEN2 model.

- **2025/01/22**: Update ComfyUI-RMBG to **v1.6.0** with new Face Segment custom node ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v160-20250122) )
![RMBG_v1 6 0](https://github.com/user-attachments/assets/9ccefec1-4370-4708-a12d-544c90888bf2)

  - Added a new custom node for face parsing and segmentation
  - Support for 19 facial feature categories (Skin, Nose, Eyes, Eyebrows, etc.)
  - Precise facial feature extraction and segmentation
  - Multiple feature selection for combined segmentation
  - Same parameter controls as other RMBG nodes
    
- **2025/01/05**: Update ComfyUI-RMBG to **v1.5.0** with new Fashion and accessories Segment custom node ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v150-20250105) )
![RMBGv_1 5 0](https://github.com/user-attachments/assets/a250c1a6-8425-4902-b902-a6e1a8bfe959)

  - Added a new custom node for fashion segmentation.

- **2025/01/02**: Update ComfyUI-RMBG to **v1.4.0** with new Clothes Segment node ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v140-20250102) )
![rmbg_v1 4 0](https://github.com/user-attachments/assets/978c168b-03a8-4937-aa03-06385f34b820)

  - Added intelligent clothes segmentation with 18 different categories
  - Support multiple item selection and combined segmentation
  - Same parameter controls as other RMBG nodes
  
- **2024/12/29**: Update ComfyUI-RMBG to **v1.3.2** with background handling ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v132-20241229) )
  - Enhanced background handling to support RGBA output when "Alpha" is selected.
  - Ensured RGB output for all other background color selections.

- **2024/12/25**: Update ComfyUI-RMBG to **v1.3.1** with bug fixes ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v131-20241225) )
  - Fixed an issue with mask processing when the model returns a list of masks.
  - Improved handling of image formats to prevent processing errors.

- **2024/12/23**: Update ComfyUI-RMBG to **v1.3.0** with new Segment node ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v130-20241223) )
![rmbg v1.3.0](https://github.com/user-attachments/assets/7607546e-ffcb-45e2-ab90-83267292757e)

  - Added text-prompted object segmentation
  - Support both tag-style ("cat, dog") and natural language ("a person wearing red jacket") prompts
  - Multiple models: SAM (vit_h/l/b) and GroundingDINO (SwinT/B) (as always model file will be downloaded automatically when first time using the specific model)
  - This update requires install requirements.txt

- **2024/12/12**: Update Comfyui-RMBG ComfyUI Custom Node to **v1.2.2** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v122-20241212) )
![RMBG1 2 2](https://github.com/user-attachments/assets/cb7b1ad0-a2ca-4369-9401-54957af6c636)

- **2024/12/02**: Update Comfyui-RMBG ComfyUI Custom Node to **v1.2.1** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v121-20241202) )
![GIF_TO_AWEBP](https://github.com/user-attachments/assets/7f8275d5-06e5-4880-adfe-930f045df673)

- **2024/11/29**: Update Comfyui-RMBG ComfyUI Custom Node to **v1.2.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v120-20241129) )
![RMBGv1 2 0](https://github.com/user-attachments/assets/4fd10123-6c95-4f9e-8d25-fdb39b5fc792)

- **2024/11/21**: Update Comfyui-RMBG ComfyUI Custom Node to **v1.1.0** ( [update.md](https://github.com/1038lab/ComfyUI-RMBG/blob/main/update.md#v110-20241121) )
![comfyui-rmbg version compare](https://github.com/user-attachments/assets/2d23cf42-ca74-49e5-a8bf-9de377bd71aa)

## Features
- Background Removal (RMBG, BiRefNet V2 & RMBG-3.0 Nodes)
  - Multiple models: BiRefNet V2 (`DIS5K` / `Lite-DIS5K` / `HRSOD` / `COD`), RMBG-3.0 (FP8 / NVFP4 / BF16 via ComfyUI native `Fibo 2.0`), RMBG-2.0, INSPYRENET, BEN, BEN2, BEN3
  - Various background options (`Alpha` / `Color`), `refine_foreground`, and selective `unload_model`
  - Batch processing support

- Promptable Alpha Matting (MultiMatte)
  - Text-prompted continuous alpha matting built on SAM 3 (`1038lab/MultiMatte`) for hair, glass, and semi-transparent subjects

- Transparent Layer Extraction & RGBA Generation (AlphaAnything)
  - All-in-one `AlphaAnything (RMBG)` node supporting 4 adapters: extract fine hairs, glass, smoke, or clean background layers from photos (`i2rgba`), or generate native transparent assets directly from text (`t2rgba`) using FLUX.2 Klein 9B (fast 4-step) or Qwen-Image (Apache-2.0)
  
- Object Segmentation (Segment Node)
  - Text-prompted object detection
  - Support both tag-style and natural language inputs
  - High-precision segmentation with SAM
  - Flexible parameter controls

- SAM2 Segmentation
  - Text-prompted segmentation with the latest SAM2 models (Tiny/Small/Base+/Large)
  - Automatic model download on first use, with manual download option

- SAM3 Multiplex Segmentation
  - Advanced multiplex concept segmentation with native `safetensors` model weights (`sam3.safetensors`, `sam3.1_multiplex_fp16.safetensors`)
  - Merged or separate multi-segment output modes, confidence thresholds, and segment picking
  - Automatic model download on first use, with manual download option

![RMBG Demo](https://github.com/user-attachments/assets/f3ffa3c4-5a21-4c0c-a078-b4ffe681c4c4)

## Installation

### Method 1. install on ComfyUI-Manager, search `Comfyui-RMBG` and install
install requirment.txt in the ComfyUI-RMBG folder
  ```bash
  ./ComfyUI/python_embeded/python -m pip install -r requirements.txt
  ```
> [!NOTE]
> Windows desktop app: if the app crashes after install, set `PYTHONUTF8=1` before installing requirements, then retry.

> [!NOTE]
> YOLO nodes require the optional `ultralytics` package. Install it only if you need YOLO to avoid dependency conflicts: `./ComfyUI/python_embeded/python -m pip install ultralytics --no-deps`.

> [!TIP]
> Note: If your environment cannot install dependencies with the system Python, you can use ComfyUI's embedded Python instead.
> Example (embedded Python): `./ComfyUI/python_embeded/python.exe -m pip install --no-user --no-cache-dir -r requirements.txt`

### Method 2. Clone this repository to your ComfyUI custom_nodes folder:
  ```bash
  cd ComfyUI/custom_nodes
  git clone https://github.com/1038lab/ComfyUI-RMBG
  ```
  install requirment.txt in the ComfyUI-RMBG folder
  ```bash
  ./ComfyUI/python_embeded/python -m pip install -r requirements.txt
  ```

### Method 3: Install via Comfy CLI
  Ensure `pip install comfy-cli` is installed.
  Installing ComfyUI `comfy install` (if you don't have ComfyUI Installed)
  install the ComfyUI-RMBG, use the following command:
  ```bash
  comfy node install ComfyUI-RMBG
  ```
  install requirment.txt in the ComfyUI-RMBG folder
  ```bash
  ./ComfyUI/python_embeded/python -m pip install -r requirements.txt
  ```

### 4. Manually download the models:
- Most models can be automatically downloaded to `ComfyUI/models/RMBG/` on first use. VRMBG-3.0 requires manual download due to official BRIA license terms.
- AlphaAnything adapters ([WLuLi/AlphaAnything](https://huggingface.co/WLuLi/AlphaAnything)) auto-download into `/ComfyUI/models/RMBG/AlphaAnything/` on first run, paired with ComfyUI's native FLUX.2 Klein 9B or Qwen-Image / Qwen-Image-Edit `diffusion_models`, `text_encoders`, and `vae` (see [AlphaAnything Setup](#alphaanything) for direct links).
- Manually download the RMBG-3.0 weights from [1038lab/RMBG-3.0](https://huggingface.co/1038lab/RMBG-3.0) (`RMBG-3.0-fp8.safetensors`, `RMBG-3.0-nvfp4.safetensors`, or `RMBG-3.0-bf16.safetensors`) into `/ComfyUI/models/diffusion_models/`, paired with `qwen3vl_4b` ([Comfy-Org/Qwen3-VL](https://huggingface.co/Comfy-Org/Qwen3-VL), `Load CLIP` type: `fibo2`) in `/ComfyUI/models/text_encoders/` and [`flux2-vae.safetensors`](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) in `/ComfyUI/models/vae/` (see [RMBG-3.0 Setup](#rmbg-30) for direct links).
- Manually download the MultiMatte model from [1038lab/MultiMatte](https://huggingface.co/1038lab/MultiMatte) (`MultiMatte-bf16.safetensors`, `MultiMatte-fp8.safetensors`, or `MultiMatte.safetensors`) into `/ComfyUI/models/RMBG/MultiMatte` (or let the node auto-download on first run).
- Manually download the RMBG-2.0 model by visiting this [link](https://huggingface.co/1038lab/RMBG-2.0), then download the files and place them in the `/ComfyUI/models/RMBG/RMBG-2.0` folder.
- Manually download the VRMBG-3.0 model by visiting official [briaai/VRMBG-3.0](https://huggingface.co/briaai/VRMBG-3.0), then download the files (`config.json`, `model.safetensors`, `model.py`, `vrmbg3_config.py`) and place them in the `/ComfyUI/models/RMBG/VRMBG-3.0` folder.
- Manually download the FeyNoBg model by visiting this [link](https://huggingface.co/1038lab/FeyNobg), then download the files (`config.json`, `FeyNobg.safetensors`, `preprocessor_config.json`) and place them in the `/ComfyUI/models/RMBG/FeyNoBg` folder.
- Manually download the Finegrain Box Segmenter model by visiting this [link](https://huggingface.co/1038lab/finegrain-box-segmenter), then download the files (`finegrain-box-segmenter.safetensors`) and place them in the `/ComfyUI/models/RMBG/finegrain-box-segmenter` folder.
- Manually download the INSPYRENET models by visiting the [link](https://huggingface.co/1038lab/inspyrenet), then download the files and place them in the `/ComfyUI/models/RMBG/INSPYRENET` folder.
- Manually download the BEN model by visiting the [link](https://huggingface.co/1038lab/BEN), then download the files and place them in the `/ComfyUI/models/RMBG/BEN` folder.
- Manually download the BEN2 model by visiting the [link](https://huggingface.co/1038lab/BEN2), then download the files and place them in the `/ComfyUI/models/RMBG/BEN2` folder.
- Manually download the BEN3 model by visiting the [link](https://huggingface.co/1038lab/BEN3), then download the files (`ben3.py`, `ben3.safetensors`) and place them in the `/ComfyUI/models/RMBG/BEN3` folder.
- Manually download the BiRefNet-HR by visiting the [link](https://huggingface.co/1038lab/BiRefNet_HR), then download the files and place them in the `/ComfyUI/models/RMBG/BiRefNet-HR` folder.
- Manually download the SAM models by visiting the [link](https://huggingface.co/1038lab/sam), then download the files and place them in the `/ComfyUI/models/SAM` folder.
- Manually download the SAM2 models by visiting the [link](https://huggingface.co/1038lab/sam2), then download the files (e.g., `sam2.1_hiera_tiny.safetensors`, `sam2.1_hiera_small.safetensors`, `sam2.1_hiera_base_plus.safetensors`, `sam2.1_hiera_large.safetensors`) and place them in the `/ComfyUI/models/sam2` folder.
- Manually download the SAM3 models by visiting the [link](https://huggingface.co/1038lab/sam3), then download the files (e.g., `sam3.safetensors`, `sam3.1_multiplex_fp16.safetensors`) and place them in the `/ComfyUI/models/sam3` folder.
- Manually download the GroundingDINO models by visiting the [link](https://huggingface.co/1038lab/GroundingDINO), then download the files and place them in the `/ComfyUI/models/grounding-dino` folder.
- Manually download the Clothes Segment model by visiting the [link](https://huggingface.co/1038lab/segformer_clothes), then download the files and place them in the `/ComfyUI/models/RMBG/segformer_clothes` folder.
- Manually download the Fashion Segment model by visiting the [link](https://huggingface.co/1038lab/segformer_fashion), then download the files and place them in the `/ComfyUI/models/RMBG/segformer_fashion` folder.
- Manually download BiRefNet models by visiting the [link](https://huggingface.co/1038lab/BiRefNet), then download the files and place them in the `/ComfyUI/models/RMBG/BiRefNet` folder.
- Manually download BiRefNet V2 models by visiting [1038lab/BiRefNet-v2](https://huggingface.co/1038lab/BiRefNet-v2) (`birefnet_v2_dis5k.safetensors`, `birefnet_v2_lite_dis5k.safetensors`, `birefnet_v2_cod.safetensors`, `birefnet_v2_hrsod.safetensors`) into `/ComfyUI/models/RMBG/BiRefNet-v2/` (or let the node auto-download on first run; also reuses existing weights in `/ComfyUI/models/background_removal/`).
- Manually download SDMatte safetensors models by visiting the [link](https://huggingface.co/1038lab/SDMatte), then download the files and place them in the `/ComfyUI/models/RMBG/SDMatte` folder.

## Usage  
### RMBG Node
![RMBG](https://github.com/user-attachments/assets/cd0eb92e-8f2e-4ae4-95f1-899a6d83cab6)

### Optional Settings :bulb: Tips
| Optional Settings    | :memo: Description                                                           | :bulb: Tips                                                                                   |
|----------------------|-----------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| **Sensitivity**      | Adjusts the strength of mask detection. Higher values result in stricter detection. | Default value is 0.5. Adjust based on image complexity; more complex images may require higher sensitivity. |
| **Processing Resolution** | Controls the processing resolution of the input image, affecting detail and memory usage. | Choose a value between 256 and 2048, with a default of 1024. Higher resolutions provide better detail but increase memory consumption. |
| **Mask Blur**        | Controls the amount of blur applied to the mask edges, reducing jaggedness. | Default value is 0. Try setting it between 1 and 5 for smoother edge effects.                    |
| **Mask Offset**      | Allows for expanding or shrinking the mask boundary. Positive values expand the boundary, while negative values shrink it. | Default value is 0. Adjust based on the specific image, typically fine-tuning between -10 and 10. |
| **Background**      | Choose output background color | Alpha (transparent background) Black, White, Green, Blue, Red |
| **Invert Output**      | Flip mask and image output | Invert both image and mask output |
| **Refine Foreground** | Use Fast Foreground Color Estimation to optimize transparent background | Enable for better edge quality and transparency handling |
| **Performance Optimization** | Properly setting options can enhance performance when processing multiple images. | If memory allows, consider increasing `process_res` and `mask_blur` values for better results, but be mindful of memory usage. |

### Basic Usage
1. Load `RMBG (Remove Background)` node from the `🧪AILab/🧽RMBG` category
2. Connect an image to the input
3. Select a model from the dropdown menu
4. select the parameters as needed (optional)
3. Get two outputs:
   - IMAGE: Processed image with transparent, black, white, green, blue, or red background
   - MASK: Binary mask of the foreground

### Parameters
- `sensitivity`: Controls the background removal sensitivity (0.0-1.0)
- `process_res`: Processing resolution (512-2048, step 128)
- `mask_blur`: Blur amount for the mask (0-64)
- `mask_offset`: Adjust mask edges (-20 to 20)
- `background`: Choose output background color
- `invert_output`: Flip mask and image output
- `optimize`: Toggle model optimization

### Segment Node
1. Load `Segment (RMBG)` node from the `🧪AILab/🧽RMBG` category
2. Connect an image to the input
3. Enter text prompt (tag-style or natural language)
4. Select SAM and GroundingDINO models
5. Adjust parameters as needed:
   - Threshold: 0.25-0.35 for broad detection, 0.45-0.55 for precision
   - Mask blur and offset for edge refinement
   - Background color options

<details>
<summary><h2>About Models</h2></summary>

## BiRefNet V2
![BiRefNet V2](example_workflows/BiRefNet_V2.png)

> Requires the latest ComfyUI version with native BiRefNet V2 support.

BiRefNet V2 (`BiRefNet V2 (RMBG)`) delivers next-generation background removal with cleaner fine-detail preservation and faster inference using ComfyUI's native acceleration ([1038lab/BiRefNet-v2](https://huggingface.co/1038lab/BiRefNet-v2) | [Workflow](example_workflows/BiRefNet_V2.json)):
- **4 Specialized Variants**: Auto-downloaded on first use to `ComfyUI/models/RMBG/BiRefNet-v2/`, or automatically reused from `ComfyUI/models/background_removal/` without re-downloading.
- **Full RMBG Post-Processing**: Supports configurable `process_res` (256–4096, step 32), `sensitivity`, `mask_blur`, `mask_offset`, `invert_output`, `refine_foreground`, collapsible `Advanced` controls, `unload_model`, and `Alpha` / `Color` background compositing.

| Model | Size | Best For |
| :--- | :--- | :--- |
| `BiRefNet-v2-DIS5K` | 596 MB | General background removal that keeps fine details like hair, wires, and thin structures |
| `BiRefNet-v2-Lite-DIS5K` | 68 MB | Lightweight version (~2x faster) for batch processing and lower VRAM |
| `BiRefNet-v2-HRSOD` | 596 MB | Cutting out the main subject from high-resolution photos (raise `process_res` to 2048+) |
| `BiRefNet-v2-COD` | 596 MB | Camouflaged objects that blend closely into their surroundings |

## AlphaAnything
AlphaAnything ([WLuLi/AlphaAnything](https://huggingface.co/WLuLi/AlphaAnything)) lets you either pull clean transparent layers out of existing photos or generate brand-new transparent PNG assets directly from text — all inside the single **`AlphaAnything (RMBG)`** node ([FLUX.2 Klein Workflow](example_workflows/AlphaAnything_FLUX2_Klein_I2RGBA.json) | [Qwen-Image-Edit Workflow](example_workflows/AlphaAnything_Qwen_Edit_I2RGBA.json)):
- **Extract transparent layers from any photo (`i2rgba`)**: Connect `Load Image` to `image` and describe what you want to keep (e.g., `"the main foreground subject"`, `"the glass bottle"`, `"the clean background"`). It preserves wispy hair, pet fur, translucent glass, reflections, and smoke — and can even extract a clean, foreground-removed background layer.
- **Generate transparent assets from text (`t2rgba`)**: Leave `image` disconnected, pick a `t2rgba` option, and generate stickers, icons, glassware, flowers, or design elements with real alpha transparency directly from prompts — no white-background cleanup needed.
- **Zero Dependency Hassle**: Works out of the box with ComfyUI's built-in `Load Diffusion Model`, `Load CLIP`, and `Load VAE` loaders (compatible with FP8/GGUF/BF16 weights). The matching adapter (~450 MB) downloads automatically into `ComfyUI/models/RMBG/AlphaAnything/` on first run.

### Which Model Should I Choose?

| Adapter | What It Does | Speed & VRAM | License | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`FLUX.2 Klein 9B - Image to RGBA (i2rgba)`** | Photo → transparent foreground or clean background layer *(needs `image`)* | **Fastest** (~9 GB FP8, **4 steps** on 12–16 GB GPUs) | Non-Commercial (FLUX) | Everyday cutouts of hair, fur, glass, smoke, or background removal |
| **`FLUX.2 Klein 9B - Text to RGBA (t2rgba)`** | Text prompt → transparent PNG *(no `image` needed)* | **Fastest** (~9 GB FP8, **4 steps** on 12–16 GB GPUs) | Non-Commercial (FLUX) | Fast transparent assets, stickers, and design elements for personal use |
| **`Qwen-Image-Edit 2511 - Image to RGBA (i2rgba)`** | Photo → semantic object or background layer extraction *(needs `image`)* | **Heavier** (~20 GB FP8, 20–50 steps or Lightning 4-step LoRA) | **Apache-2.0 (Commercial OK)** | Complex scenes needing precise text selection or commercial workflows |
| **`Qwen-Image 2512 - Text to RGBA (t2rgba)`** | Text prompt → high-detail transparent PNG *(no `image` needed)* | **Heavier** (~20 GB FP8, 20–50 steps) | **Apache-2.0 (Commercial OK)** | Complex prompts, typography/graphics, and commercial asset generation |

**Quick Pick**:
- **Have an image to cut out / separate layers?** → Choose **`i2rgba`** (`image` connected). **Creating from text only?** → Choose **`t2rgba`** (`image` disconnected).
- **Want the fastest speed on 12–16 GB GPUs (personal/non-commercial)?** → Choose **`FLUX.2 Klein 9B`**.
- **Need commercial licensing (Apache-2.0) or stronger complex prompt understanding?** → Choose **`Qwen-Image`** / **`Qwen-Image-Edit`**.

### Required Models & Setup
Connect `Load Diffusion Model`, `Load CLIP`, and `Load VAE` directly to **`AlphaAnything (RMBG)`** using one of the two backbone families below:

#### Option 1: FLUX.2 Klein 9B (Recommended for 4-Step Fast Extraction / Generation)
| Component | ComfyUI Loader & Setting | Download (Click to Download) | Save To |
| :--- | :--- | :--- | :--- |
| **Diffusion Model** *(pick one)* | `Load Diffusion Model` | [flux-2-klein-9b-fp8.safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8/resolve/main/flux-2-klein-9b-fp8.safetensors) *(4-step: `steps=4, cfg=1.0`)*<br>[flux-2-klein-base-9b-fp8.safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/resolve/main/flux-2-klein-base-9b-fp8.safetensors) *(Base: `steps=20–50, cfg=4.0`)* | `ComfyUI/models/diffusion_models/` |
| **CLIP / Text Encoder** | `Load CLIP` (**Type: `flux2`**) | [qwen_3_8b_fp8mixed.safetensors](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors) *(or `qwen_3_8b.safetensors`)* | `ComfyUI/models/text_encoders/` |
| **VAE** | `Load VAE` | [flux2-vae.safetensors](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/resolve/main/split_files/vae/flux2-vae.safetensors) *(NOT FLUX.1 `ae.sft`)* | `ComfyUI/models/vae/` |

#### Option 2: Qwen-Image / Qwen-Image-Edit (Apache-2.0)
| Component | ComfyUI Loader & Setting | Download (Click to Download) | Save To |
| :--- | :--- | :--- | :--- |
| **Diffusion Model** *(pick by task)* | `Load Diffusion Model` | **i2rgba**: [qwen_image_edit_2511_fp8mixed.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-Edit/resolve/main/split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors)<br>**t2rgba**: [qwen_image_2512_fp8_e4m3fn.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors) | `ComfyUI/models/diffusion_models/` |
| **CLIP / Text Encoder** | `Load CLIP` (**Type: `qwen_image`**) | [qwen_2.5_vl_7b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors) | `ComfyUI/models/text_encoders/` |
| **VAE** | `Load VAE` | [qwen_image_vae.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/vae/qwen_image_vae.safetensors) | `ComfyUI/models/vae/` |

> Recommended sampling settings for Qwen-Image / Qwen-Image-Edit: `steps = 20–50`, `cfg = 4.0` (or pair with a `Qwen-Image-Edit-2511-Lightning-4steps` LoRA for `steps = 4, cfg = 1.0`). Adapters auto-download from [WLuLi/AlphaAnything](https://huggingface.co/WLuLi/AlphaAnything).

## RMBG-3.0
![RMBG_V3](example_workflows/RMBG_V3.jpg)

RMBG-3.0 brings BRIA AI's latest-generation background removal directly into ComfyUI using native `Load Diffusion Model`, `Load CLIP`, and `Load VAE` nodes ([Workflow](example_workflows/RMBG_V3.json)):
- **Clean semi-transparent edges**: Captures wispy hair, pet fur, glassware, sheer fabrics, fences, and motion-blurred outlines with smooth, natural transparency instead of harsh cutout edges or white halos.
- **Handles messy backgrounds**: Reliably separates subjects even when foreground and background colors are similar or cluttered.

### Required Models & Setup (Manual Download)
Unlike other nodes that auto-download, `RMBG-3.0 (RMBG)` uses ComfyUI's native loaders and requires **3 model files** placed in the folders below:

| Component | ComfyUI Loader & Setting | Download (Click to Download) | Save To |
| :--- | :--- | :--- | :--- |
| **Diffusion Model** *(pick one)* | `Load Diffusion Model` | [RMBG-3.0-fp8.safetensors](https://huggingface.co/1038lab/RMBG-3.0/resolve/main/RMBG-3.0-fp8.safetensors) *(7.57 GB, recommended)*<br>[RMBG-3.0-nvfp4.safetensors](https://huggingface.co/1038lab/RMBG-3.0/resolve/main/RMBG-3.0-nvfp4.safetensors) *(5.43 GB, RTX 50 series)*<br>[RMBG-3.0-bf16.safetensors](https://huggingface.co/1038lab/RMBG-3.0/resolve/main/RMBG-3.0-bf16.safetensors) *(15.14 GB, full BF16)* | `ComfyUI/models/diffusion_models/` |
| **CLIP / Text Encoder** *(pick one)* | `Load CLIP` (**Type: `fibo2`**) | [qwen3vl_4b_bf16.safetensors](https://huggingface.co/Comfy-Org/Qwen3-VL/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors) *(recommended)*<br>[qwen3vl_4b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Qwen3-VL/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors) *(lower VRAM)* | `ComfyUI/models/text_encoders/` |
| **VAE** | `Load VAE` | [flux2-vae.safetensors](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) | `ComfyUI/models/vae/` |

> Make sure to set `type` to **`fibo2`** in the `Load CLIP` node, then connect `MODEL`, `CLIP`, and `VAE` directly to `RMBG-3.0 (RMBG)`.

## MultiMatte
![MultiMatte](example_workflows/MultiMatte.jpg)

MultiMatte lets you extract fine, hair-level cutouts of either the main subject or any specific part of an image just by typing what you want ([1038lab/MultiMatte](https://huggingface.co/1038lab/MultiMatte) | [Workflow](example_workflows/MultiMatte.json)):
- **Cut out anything with simple text — or leave it blank**: Type what you want to keep (e.g., `"person"`, `"woman in red"`, `"flowing hair"`, `"glass bottle"`, `"wedding veil"`), or leave the prompt empty to automatically extract the main foreground subject.
- **Soft, natural edges instead of jagged SAM cutouts**: Unlike standard segmentation masks that cut with hard edges, MultiMatte preserves delicate strands of hair, fur, and semi-transparent materials, with built-in edge color cleanup to prevent dark or colored fringes.
- **Plug-and-play**: Automatically downloads your chosen size (`MultiMatte-bf16 (1.57GB)` default, `MultiMatte-fp8 (0.84GB)` for smaller downloads, or `MultiMatte-fp32 (3.13GB)`) into `ComfyUI/models/RMBG/MultiMatte/` without needing any extra third-party packages or breaking existing ComfyUI environments.

## RMBG-2.0
RMBG-2.0 is is developed by BRIA AI and uses the BiRefNet architecture which includes:
- High accuracy in complex environments
- Precise edge detection and preservation
- Excellent handling of fine details
- Support for multiple objects in a single image
- Output Comparison
- Output with background
- Batch output for video
The model is trained on a diverse dataset of over 15,000 high-quality images, ensuring:
- Balanced representation across different image types
- High accuracy in various scenarios
- Robust performance with complex backgrounds

## INSPYRENET
INSPYRENET is specialized in human portrait segmentation, offering:
- Fast processing speed
- Good edge detection capability
- Ideal for portrait photos and human subjects

## BEN
BEN is robust on various image types, offering:
- Good balance between speed and accuracy
- Effective on both simple and complex scenes
- Suitable for batch processing

## BEN2
BEN2 is a more advanced version of BEN, offering:
- Improved accuracy and speed
- Better handling of complex scenes
- Support for more image types
- Suitable for batch processing

## BEN3
BEN3 (Background Erase Network 3) pairs a DINOv3 ViT-B/16 backbone with a multi-hypothesis DPT segmentation head and learned mask scoring (`1038lab/BEN3`):
- Fine-detail foreground segmentation at 1024px resolution (requires `transformers >= 4.56.0`)
- Multi-hypothesis mask prediction with automatic best-candidate selection
- Native FP16 CUDA acceleration and batch processing support

## VRMBG-3.0
VRMBG-3.0 is a dedicated temporal video and image sequence background matting model by BRIA AI:
- Temporal consistency: Autoregressive state tracking conditioned on prior frame foreground features to eliminate boundary jitter.
- Chunked video processing: Supports batch-by-batch execution on long sequences without memory fragmentation.
- Native 1024x1024 resolution inference.
- Manual model placement: Requires manual download of files from [briaai/VRMBG-3.0](https://huggingface.co/briaai/VRMBG-3.0) into `ComfyUI/models/RMBG/VRMBG-3.0/`.

## FeyNoBg
FeyNoBg is an ultra-fine dichotomous matting model featuring a deepened Swin-L backbone (263M parameters):
- Boundary reconstruction: Excels at complex dichotomous image segmentation.
- Wispy & transparent subjects: Exceptional accuracy on wispy hair strands, animal fur, transparent glassware, lace, and motion-blurred edges with zero trimap required.
- Sub-pixel foreground edge refinement: Built-in boundary optimizer ensuring crisp, halo-free results.

## Finegrain Box Segmenter
Finegrain Box Segmenter provides 1024px high-definition prompt-guided object matting:
- Swin-B MVANet architecture: High-resolution salient object matting optimized for 1024px images.
- Florence-2 & YOLO integration: Seamlessly connects to detection `BBOX` outputs for automated, targeted segmentation.
- Robust boundary definition: Preserves fine details, hard edges, and object textures.

## BIREFNET MODELS
BIREFNET is a powerful model for image segmentation, offering:
- BiRefNet-general purpose model (balanced performance)
- BiRefNet_512x512 model (optimized for 512x512 resolution)
- BiRefNet-portrait model (optimized for portrait/human matting)
- BiRefNet-matting model (general purpose matting)
- BiRefNet-HR model (high resolution up to 2560x2560)
- BiRefNet-HR-matting model (high resolution matting)
- BiRefNet_lite model (lightweight version for faster processing)
- BiRefNet_lite-2K model (lightweight version for 2K resolution)

## Lucida
Lucida is a [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) fine-tune by [egeorcun](https://github.com/egeorcun/lucida) (MIT License), optimized for cases where general-purpose background removers fall apart:
- Semi-transparent objects (glass, reflections)
- Camouflaged subjects
- Text, logos, and typography with soft shadows
- Glow/VFX effects
- Illustrations and line art
- Print designs (stickers, tees)
- Original model: [egeorcun/lucida](https://huggingface.co/egeorcun/lucida)
  
## SAM
SAM is a powerful model for object detection and segmentation, offering:
- High accuracy in complex environments
- Precise edge detection and preservation
- Excellent handling of fine details
- Support for multiple objects in a single image
- Output Comparison
- Output with background
- Batch output for video

## SAM2
SAM2 is the latest segmentation model family designed for efficient, high-quality text-prompted segmentation:
- Multiple sizes: Tiny, Small, Base+, Large
- Optimized inference with strong accuracy
- Automatic download on first use; manual placement supported in `ComfyUI/models/sam2`

## SAM3 (Segment Anything Model 3)
SAM3 Multiplex is the state-of-the-art model for fine-grained concept grounding and segmentation:
- Native `safetensors` format support (`sam3.safetensors`, `sam3.1_multiplex_fp16.safetensors`)
- High-precision text-prompted segmentation with multiplex capability
- Multi-segment isolation (Merged vs. Separate masks) and confidence controls
- Automatic download on first use; manual placement supported in `ComfyUI/models/sam3`

## GroundingDINO
GroundingDINO is a model for text-prompted object detection and segmentation, offering:
- High accuracy in complex environments
- Precise edge detection and preservation
- Excellent handling of fine details
- Support for multiple objects in a single image
- Output Comparison
- Output with background
- Batch output for video

## BiRefNet Models
- BiRefNet-general purpose model (balanced performance)
- BiRefNet_512x512 model (optimized for 512x512 resolution)
- BiRefNet-portrait model (optimized for portrait/human matting)
- BiRefNet-matting model (general purpose matting)
- BiRefNet-HR model (high resolution up to 2560x2560)
- BiRefNet-HR-matting model (high resolution matting)
- BiRefNet_lite model (lightweight version for faster processing)
- BiRefNet_lite-2K model (lightweight version for 2K resolution)
- Lucida model (BiRefNet fine-tune for transparent objects, camouflage, text/logos, glow/VFX, illustrations)
</details>


## Requirements
- ComfyUI
- Python 3.10+
- Required packages (automatically installed):
  - huggingface-hub>=0.19.0
  - transparent-background>=1.1.2
  - segment-anything>=1.0
  - groundingdino-py>=0.4.0
  - opencv-python>=4.7.0
  - onnxruntime>=1.15.0
  - onnxruntime-gpu>=1.15.0
  - protobuf>=3.20.2,<6.0.0
  - hydra-core>=1.3.0
  - omegaconf>=2.3.0
  - iopath>=0.1.9

### SDMatte models (manual download)
- Auto-download on first run to `models/RMBG/SDMatte/`
- If network restricted, place weights manually:
  - `models/RMBG/SDMatte/SDMatte.safetensors` (standard) or `SDMatte_plus.safetensors` (plus)
  - Components (config files) are auto-downloaded; if needed, mirror the structure from the Hugging Face repo to `models/RMBG/SDMatte/` (`scheduler/`, `text_encoder/`, `tokenizer/`, `unet/`, `vae/`)

## Troubleshooting (short)
- 401 error when initializing GroundingDINO / missing `models/sam2`:
  - Delete `%USERPROFILE%\.cache\huggingface\token` (and `%USERPROFILE%\.huggingface\token` if present)
  - Ensure no `HF_TOKEN`/`HUGGINGFACE_TOKEN` env vars are set
  - Re-run; public repos download anonymously (no login required)
- Preview shows "Required input is missing: images":
  - Ensure image outputs are connected and upstream nodes ran successfully

## Credits
- AlphaAnything: https://huggingface.co/WLuLi/AlphaAnything (Code: https://github.com/WLuLi/AlphaAnything)
- RMBG-3.0: https://huggingface.co/briaai/RMBG-3.0 (Quantized mirror: https://huggingface.co/1038lab/RMBG-3.0)
- MultiMatte: https://huggingface.co/feyninc/multimatte (Mirror: https://huggingface.co/1038lab/MultiMatte)
- RMBG-2.0: https://huggingface.co/briaai/RMBG-2.0
- VRMBG-3.0: https://huggingface.co/briaai/VRMBG-3.0
- FeyNoBg: https://huggingface.co/1038lab/FeyNobg
- Finegrain Box Segmenter: https://huggingface.co/1038lab/finegrain-box-segmenter
- INSPYRENET: https://github.com/plemeri/InSPyReNet
- BEN: https://huggingface.co/PramaLLC/BEN
- BEN2: https://huggingface.co/PramaLLC/BEN2
- BEN3: https://huggingface.co/PramaLLC/BEN3 (Safetensors mirror: https://huggingface.co/1038lab/BEN3)
- BiRefNet: https://huggingface.co/ZhengPeng7
- Lucida: https://huggingface.co/egeorcun/lucida
- SAM: https://huggingface.co/facebook/sam-vit-base
- SAM2: https://huggingface.co/1038lab/sam2
- SAM3: https://huggingface.co/1038lab/sam3
- GroundingDINO: https://github.com/IDEA-Research/GroundingDINO
- Clothes Segment: https://huggingface.co/mattmdjaga/segformer_b2_clothes
- SDMatte: https://github.com/vivoCameraResearch/SDMatte

- Created by: [AILab](https://github.com/1038lab)

## Star History

<a href="https://www.star-history.com/?repos=1038lab%2Fcomfyui-rmbg&type=date&legend=bottom-right">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=1038lab/comfyui-rmbg&type=date&theme=dark&legend=bottom-right&sealed_token=_r4Yead61QJlSCAqS6Zz9tfOuXeFkjZhDxyS1QyOU0Vg2po4sjwfRUuUrwGP2l1ZsfQZxi6LksxNtt5KsLn0cdUGQmFy-7yZ53ACJbkes4stgYf-evrrteKWj_vqco3RoSYziix99iaywn8Lwm5RoxZgJw6PBdyMNNmJwbNvIyY3i6a0LBJUERBFJp4W" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=1038lab/comfyui-rmbg&type=date&legend=bottom-right&sealed_token=_r4Yead61QJlSCAqS6Zz9tfOuXeFkjZhDxyS1QyOU0Vg2po4sjwfRUuUrwGP2l1ZsfQZxi6LksxNtt5KsLn0cdUGQmFy-7yZ53ACJbkes4stgYf-evrrteKWj_vqco3RoSYziix99iaywn8Lwm5RoxZgJw6PBdyMNNmJwbNvIyY3i6a0LBJUERBFJp4W" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=1038lab/comfyui-rmbg&type=date&legend=bottom-right&sealed_token=_r4Yead61QJlSCAqS6Zz9tfOuXeFkjZhDxyS1QyOU0Vg2po4sjwfRUuUrwGP2l1ZsfQZxi6LksxNtt5KsLn0cdUGQmFy-7yZ53ACJbkes4stgYf-evrrteKWj_vqco3RoSYziix99iaywn8Lwm5RoxZgJw6PBdyMNNmJwbNvIyY3i6a0LBJUERBFJp4W" />
 </picture>
</a>

If this custom node helps you or you like my work, please give me ⭐ on this repo! It's a great encouragement for my efforts!

## License
GPL-3.0 License
