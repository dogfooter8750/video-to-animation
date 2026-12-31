<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
[한국어](#외부-모델과-프로그램)

# Third-party models and programs

This repository's [LICENSE](LICENSE) and [NOTICE](NOTICE) do not change the license of material that outside providers supply. The repository and the source ZIP contain the MHR and GNM data below and its license. You obtain the external code, weights, drivers and executables yourself. When you make a separate distribution or service, check each provider's latest terms and the files actually included.

## Check before preparing the models

Check the pinned versions and hashes ([first models](models/manifest.json), [added later](models/added.json)) and follow the [installation guide](README.md). `models --public-only` prepares just the two public models in the table below. Use the full `models` command only with an account you have had approved, under each provider's terms. You apply, sign in and review the terms yourself.

| Material | Provider and terms | How it is obtained |
| --- | --- | --- |
| SAM 2.1 Hiera Large | [Meta SAM 2 source and checkpoints](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4#license), Apache-2.0. The [optional CUDA code](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/LICENSE_cctorch) is BSD-3-Clause and is not built. | Public files are downloaded from GitHub and Meta. |
| MediaPipe Pose Heavy, Hand Full and Face Landmarker | See Apache-2.0 on Google's [Pose](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy), [Hand](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) and [Face](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) model cards. | Version 1 is downloaded from Google's distribution. |
| SAM 3D Body, its checkpoint and configuration for DINOv3, and the bundled MHR | Check Meta's [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/LICENSE) and the [notices for that model](https://huggingface.co/facebook/sam-3d-body-dinov3/tree/11aaa346c7204874a1cbafe3d39a979080b2c55a). | After you are approved on the [model page](https://huggingface.co/facebook/sam-3d-body-dinov3), run `hf auth login` and `models`. The source comes from GitHub; the model and the license text come from Hugging Face. |
| DINOv3 backbone code | Check Meta's [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/91ffb6803c74aeb6927209b82560142743763dd7/LICENSE.md). | Downloaded from GitHub while the full set of models is prepared. |

The SAM and DINOv3 terms are separate. When you provide the original materials or their derivatives to others, each license and its conditions for providing copies apply. State that you used them when you publish research results, and check the restrictions on personal data, trade controls, particular end uses and reverse engineering. Do not mix the sources and models you downloaded, or the skeletons computed from them, into what you distribute. Permission to use this tool commercially does not by itself permit every use of third-party material.

### Additional permission for run-time combination

The additional permission under GNU AGPL version 3, section 7 in [NOTICE](NOTICE) applies only to project code whose file headers refer to this permission in NOTICE. You may link or combine that code at run time with the SAM 3D Body code and model distribution (including the bundled MHR) and the DINOv3 code that you have separately and lawfully obtained. NOTICE states the exact versions. This grants no permission to convey the combined work or the Meta components. The duty to provide Corresponding Source for modified versions, the duties to remote users under section 13 and the attribution term under section 7(b) all remain.

### MHR and GNM data

| Data included in the source ZIP | Source and changes | License |
| --- | --- | --- |
| [Joint table](mappings/mhr_skeleton.txt) | Meta Platforms, Inc. and affiliates. From `rig.npz` in the [official common assets](https://github.com/facebookresearch/MHR/releases/download/v1.2.2/mhr-assets-v1-common.zip) of the [MHR v1.2.2 source](https://github.com/facebookresearch/MHR/tree/137525d1f27011afe65e475b9b3071518d43f954), only the names and parent indices of the 127 joints were moved into text, in their original order. | [Apache-2.0](LICENSES/Apache-2.0.txt) · [change notice](NOTICE) |
| Head of the mannequin ([Blender](assets/mannequin/mannequin.blend), [FBX](assets/mannequin/mannequin.fbx), with fingers [Blender](assets/mannequin/mannequin_hands.blend), [FBX](assets/mannequin/mannequin_hands.fbx)) | Google LLC. The skin of the head, the eyeballs, the teeth, the tongue and the directions in which expressions move them come from GNM Head v4 in the [GNM source](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781). The looks were fitted anew, the shape of the eyes was changed, the neck was smoothed, the front teeth were given a finer and rounder shape, new pictures were made for the skin, the irises and the teeth, and lashes and brows were added. In the mannequin with fingers the expressions were mixed into the 52 values of this tool. | [Apache-2.0](LICENSES/Apache-2.0.txt) · [change notice](NOTICE) |
| Hands of the same mannequins | Meta Platforms, Inc. and affiliates. The body comes from `lod1.npz` in the [official LOD 1 assets](https://github.com/facebookresearch/MHR/releases/download/v1.2.2/mhr-assets-v1-lod1.zip) of the same MHR version. Its pose and lengths were changed to fit the skeleton of this tool, only its hands were kept, and new pictures were made for their skin. | [Apache-2.0](LICENSES/Apache-2.0.txt) · [change notice](NOTICE) |

The clothes, the shoes, the hair and all pictures in the mannequin files are this project's own. The clothes were made anew over that body. The pictures were made from photos of a face that an AI invented. They are not modeled on a real person. Every FBX file that you make contains one of these two mannequins, so it contains this head and these hands too.

The rest-pose positions and rotations are obtained by running `assets/mhr_model.pt` of the [SAM 3D Body distribution](https://huggingface.co/facebook/sam-3d-body-dinov3/tree/11aaa346c7204874a1cbafe3d39a979080b2c55a) on your own computer. `mhr_rig.json`, which combines them with the joint table, is kept only in your data folder. Do not take the Apache-2.0 license of the joint table as grounds for redistributing the model or computed results. Check the [SAM terms](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/LICENSE) and that distribution's notices first.

`mhr_face.json`, the face that the expressions are solved with, is computed on your own computer from the same `assets/mhr_model.pt`. It too is kept only in that folder and is not distributed. [mappings/face.json](mappings/face.json) holds numbers that we measured: between which three vertices of the MHR mesh each point of the face lies, and how much of each movement goes into each expression value. It does not contain the shape of the model. The numbers of the vertices and the order of the movements are those of [MHR](https://github.com/facebookresearch/MHR), which is under Apache-2.0.

## Installation and running

- [uv](https://github.com/astral-sh/uv), [Python](https://docs.python.org/3/license.html), [PyTorch · torchvision](https://pytorch.org/get-started/locally/), [NumPy](https://numpy.org/doc/stable/license.html), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [OpenCV](https://github.com/opencv/opencv-python#licensing) and others follow the license and notices of each distribution. Direct and transitive dependencies of each environment are pinned in [env](env/). `setup` downloads the packages.
- [NVIDIA CUDA](https://docs.nvidia.com/cuda/eula/index.html), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) and the related libraries and drivers come under separate product terms. Check separately whether a particular component may be redistributed. You install the NVIDIA driver yourself.
- [Blender](https://www.blender.org/about/license/) and [FFmpeg](https://ffmpeg.org/legal.html) are separate programs that you install and the tool calls. Depending on how FFmpeg was built and on libx264, GPL terms may apply. Also check the notices of the FFmpeg and other shared libraries bundled in the OpenCV wheel.
- [certifi](https://github.com/certifi/python-certifi/blob/master/LICENSE) and [tqdm](https://github.com/tqdm/tqdm/blob/master/LICENCE) include files under MPL-2.0. To modify or bundle and distribute them, look at the source availability requirement for those files and the bundled notices.

# 외부 모델과 프로그램

이 저장소의 [LICENSE](LICENSE)와 [NOTICE](NOTICE)는 외부 공급자가 제공하는 자료의 라이선스를 바꾸지 않습니다. 저장소와 소스 ZIP에는 아래 MHR 자료와 해당 라이선스를 포함합니다. 외부 코드, 가중치, 드라이버와 실행 파일은 사용자가 별도로 준비합니다. 별도의 배포판이나 서비스를 만들 때는 각 공급자의 최신 조건과 실제 포함 파일을 확인하세요.

## 모델 준비 전 확인할 사항

고정 버전과 해시([처음 모델](models/manifest.json), [나중에 더한 모델](models/added.json))를 확인하고 [설치 안내](README.ko.md)에 따라 진행하세요. `models --public-only`로 아래 표의 공개 모델 두 종류만 준비할 수 있습니다. 전체 `models`는 본인이 승인받은 계정과 각 공급자의 조건에 따라 사용하세요. 신청, 로그인과 약관 검토는 사용자가 직접 진행합니다.

| 자료 | 공급자와 조건 | 받는 방법 |
| --- | --- | --- |
| SAM 2.1 Hiera Large | [Meta SAM 2 소스와 체크포인트](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4#license) Apache-2.0. [선택적 CUDA 코드](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/LICENSE_cctorch)는 BSD-3-Clause이며 빌드하지 않습니다. | GitHub와 Meta에서 공개 파일을 받습니다. |
| MediaPipe Pose Heavy, Hand Full과 Face Landmarker | Google [Pose](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy), [Hand](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full), [Face](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) 모델 카드의 Apache-2.0을 참조하세요. | Google 배포처에서 버전 1을 받습니다. |
| SAM 3D Body, DINOv3용 체크포인트와 구성, 포함된 MHR | Meta [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/LICENSE)와 [해당 모델의 고지](https://huggingface.co/facebook/sam-3d-body-dinov3/tree/11aaa346c7204874a1cbafe3d39a979080b2c55a)를 확인하세요. | [모델 페이지](https://huggingface.co/facebook/sam-3d-body-dinov3)에서 승인을 받은 후 `hf auth login`과 `models`를 실행합니다. 소스는 GitHub, 모델과 라이선스 원문은 Hugging Face에서 받습니다. |
| DINOv3 백본 코드 | Meta [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/91ffb6803c74aeb6927209b82560142743763dd7/LICENSE.md)를 확인하세요. | 전체 모델 준비 중 GitHub에서 받습니다. |

SAM과 DINOv3 약관은 별개입니다. 원자료나 그 파생물을 타인에게 제공할 때 각 약관과 사본 제공 조건이 적용됩니다. 연구 결과 발표 시 사용 사실을 밝히고, 개인정보와 무역 통제, 특정 최종 용도 및 역공학 관련 제한도 확인하세요. 로컬에 받은 소스와 모델, 거기서 계산한 골격을 배포물에 섞지 마세요. 이 도구의 상업적 이용 허용만으로 외부 자료의 모든 용도가 허용되지는 않습니다.

### 실행 중 결합에 대한 추가 허가

[NOTICE](NOTICE)의 AGPL 제7조 추가 허가는 파일 머리에 이 허가를 표시한 자체 코드에만 적용됩니다. 사용자가 따로 합법적으로 받은 SAM 3D Body 코드와 모델 배포본(동봉된 MHR 포함), DINOv3 코드를 실행 중에 함께 쓸 수 있습니다. 정확한 버전은 NOTICE에 명시했습니다. 이 허가로 결합물이나 Meta 자료를 함께 배포할 수는 없습니다. 수정판의 대응 소스 제공, 제13조의 원격 이용자에 대한 의무와 제7조 (b)의 저작자 표기 조건은 그대로입니다.

### MHR과 GNM 자료

| 소스 ZIP에 포함된 데이터 | 출처와 변경 내역 | 라이선스 |
| --- | --- | --- |
| [관절표](mappings/mhr_skeleton.txt) | Meta Platforms, Inc. and affiliates. [MHR v1.2.2 소스](https://github.com/facebookresearch/MHR/tree/137525d1f27011afe65e475b9b3071518d43f954)의 [공식 공통 자산](https://github.com/facebookresearch/MHR/releases/download/v1.2.2/mhr-assets-v1-common.zip) 중 `rig.npz`에서 관절 127개의 이름과 부모 번호만 원래 순서대로 텍스트로 옮겼습니다. | [Apache-2.0](LICENSES/Apache-2.0.txt) · [변경 고지](NOTICE) |
| 마네킹의 머리([Blender](assets/mannequin/mannequin.blend), [FBX](assets/mannequin/mannequin.fbx), 손가락 마네킹 [Blender](assets/mannequin/mannequin_hands.blend), [FBX](assets/mannequin/mannequin_hands.fbx)) | Google LLC. 머리의 살갗, 눈알, 이, 혀와 표정이 움직이는 방향은 [GNM 소스](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781)의 GNM Head v4에서 가져왔습니다. 생김새를 새로 맞추고, 눈매를 옮기고, 목을 고르게 다듬고, 피부와 눈동자 그림을 새로 만들고, 속눈썹과 눈썹을 더했습니다. 손가락 마네킹에서는 표정을 이 도구의 52개 값으로 다시 섞었습니다. | [Apache-2.0](LICENSES/Apache-2.0.txt) · [변경 고지](NOTICE) |
| 같은 마네킹의 손 | Meta Platforms, Inc. and affiliates. 몸은 같은 MHR 버전의 [공식 LOD 1 자산](https://github.com/facebookresearch/MHR/releases/download/v1.2.2/mhr-assets-v1-lod1.zip)에 든 `lod1.npz`에서 가져왔습니다. 이 도구의 뼈대에 맞춰 자세와 길이를 바꾸고 손만 남겼습니다. | [Apache-2.0](LICENSES/Apache-2.0.txt) · [변경 고지](NOTICE) |

마네킹 파일의 옷과 신발, 머리카락, 모든 그림은 이 프로젝트가 만들었습니다. 옷은 위의 몸에 맞춰 새로 만들었습니다. 그림은 AI로 만든 가상의 얼굴 사진에서 구웠고 실제 사람을 본뜨지 않았습니다. 변환해서 만든 모든 FBX에는 두 마네킹 가운데 하나가 들어가므로 이 머리와 손도 함께 들어 있습니다.

쉼 자세의 위치와 회전은 [SAM 3D Body 배포본](https://huggingface.co/facebook/sam-3d-body-dinov3/tree/11aaa346c7204874a1cbafe3d39a979080b2c55a)의 `assets/mhr_model.pt`를 로컬에서 실행해 얻습니다. 이를 관절표와 합친 `mhr_rig.json`은 사용자 데이터 폴더에만 보관합니다. 관절표의 Apache-2.0을 모델이나 계산 결과의 재배포 근거로 삼지 마세요. [SAM 약관](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/LICENSE)과 해당 배포본의 고지를 먼저 확인하세요.

표정을 풀 때 쓰는 얼굴 `mhr_face.json`도 같은 `assets/mhr_model.pt`에서 사용자 PC가 계산합니다. 역시 그 폴더에만 두고 배포하지 않습니다. [mappings/face.json](mappings/face.json)은 우리가 잰 숫자입니다. 얼굴의 점마다 MHR 메시의 어느 세 꼭짓점 사이에 있는지, 표정 값마다 움직임이 얼마나 섞이는지를 담았고 모델의 모양은 들어 있지 않습니다. 메시의 번호와 움직임의 차례는 Apache-2.0인 [MHR](https://github.com/facebookresearch/MHR)의 것과 같습니다.

## 설치와 실행

- [uv](https://github.com/astral-sh/uv)와 [Python](https://docs.python.org/3/license.html), [PyTorch · torchvision](https://pytorch.org/get-started/locally/), [NumPy](https://numpy.org/doc/stable/license.html), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [OpenCV](https://github.com/opencv/opencv-python#licensing) 등은 각 배포본의 라이선스와 고지를 따릅니다. 환경별 직접 의존성과 전이 의존성은 [env](env/)에 고정했습니다. `setup`으로 패키지를 받습니다.
- [NVIDIA CUDA](https://docs.nvidia.com/cuda/eula/index.html), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) 및 관련 라이브러리와 드라이버에는 별도 제품 약관이 적용됩니다. 특정 부품의 재배포 가능 여부를 따로 확인하세요. NVIDIA 드라이버는 사용자가 설치합니다.
- [Blender](https://www.blender.org/about/license/)와 [FFmpeg](https://ffmpeg.org/legal.html)는 사용자가 설치한 별도 실행 파일을 호출합니다. FFmpeg의 빌드 설정과 libx264에 따라 GPL 조건이 적용될 수 있습니다. OpenCV 휠에 동봉된 FFmpeg와 기타 공유 라이브러리의 고지도 확인하세요.
- [certifi](https://github.com/certifi/python-certifi/blob/master/LICENSE)와 [tqdm](https://github.com/tqdm/tqdm/blob/master/LICENCE)는 MPL-2.0 적용 파일을 포함합니다. 이들을 수정하거나 묶어 배포하려면 해당 파일의 소스 제공 요건과 동봉된 고지를 살펴보세요.
