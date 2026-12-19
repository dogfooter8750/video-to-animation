<!-- SPDX-License-Identifier: AGPL-3.0-or-later | Copyright 2026 dogfooter and contributors | AGPL section 7(b) attribution applies. See NOTICE. -->
# 외부 모델과 프로그램

이 저장소의 [LICENSE](LICENSE)와 [NOTICE](NOTICE)는 외부 공급자가 제공하는 코드, 가중치, 드라이버나 실행 파일의 라이선스를 바꾸지 않습니다. 저장소와 소스 ZIP에는 이 자료들을 넣지 않습니다. 사용자가 선택한 명령에 따라 공식 배포처에서 로컬 데이터 폴더로 받습니다. 별도의 배포판이나 서비스를 만들 때는 각 공급자의 최신 조건과 실제 포함 파일을 확인하세요.

## 모델 준비 전 확인할 사항

[고정 버전과 해시](models/manifest.json)를 확인하고 [설치 안내](README.md)에 따라 진행하세요. `models --public-only`로 아래 표의 공개 모델 두 종류만 준비할 수 있습니다. 전체 `models`는 본인이 승인받은 계정과 각 공급자의 조건에 따라 사용하세요. 신청, 로그인과 약관 검토는 사용자가 직접 진행합니다.

| 자료 | 공급자와 조건 | 받는 방법 |
| --- | --- | --- |
| SAM 2.1 Hiera Large | [Meta SAM 2 소스와 체크포인트](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4#license) Apache-2.0. [선택적 CUDA 코드](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/LICENSE_cctorch)는 BSD-3-Clause이며 빌드하지 않습니다. | GitHub와 Meta에서 공개 파일을 받습니다. |
| MediaPipe Pose Heavy와 Hand Full | Google [Pose](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy), [Hand](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) 모델 카드의 Apache-2.0을 참조하세요. | Google 배포처에서 버전 1을 받습니다. |
| SAM 3D Body, DINOv3용 체크포인트와 구성, 포함된 MHR | Meta [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/LICENSE)와 [해당 모델의 고지](https://huggingface.co/facebook/sam-3d-body-dinov3/tree/11aaa346c7204874a1cbafe3d39a979080b2c55a)를 확인하세요. | [모델 페이지](https://huggingface.co/facebook/sam-3d-body-dinov3)에서 승인을 받은 후 `hf auth login`과 `models`를 실행합니다. 소스는 GitHub, 모델과 라이선스 원문은 Hugging Face에서 받습니다. |
| DINOv3 백본 코드 | Meta [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/91ffb6803c74aeb6927209b82560142743763dd7/LICENSE.md)를 확인하세요. | 전체 모델 준비 중 GitHub에서 받습니다. |

SAM과 DINOv3 약관은 별개입니다. 원자료나 그 파생물을 타인에게 제공할 때 각 약관과 사본 제공 조건이 적용됩니다. 연구 결과 발표 시 사용 사실을 밝히고, 개인정보와 무역 통제, 특정 최종 용도 및 역공학 관련 제한도 확인하세요. 로컬에 받은 소스와 모델, 거기서 계산한 골격을 배포물에 섞지 마세요. 이 도구의 상업적 이용 허용만으로 외부 자료의 모든 용도가 허용되지는 않습니다.

### MHR 관절 자료

이 도구는 [SAM 3D Body 배포본](https://huggingface.co/facebook/sam-3d-body-dinov3/tree/11aaa346c7204874a1cbafe3d39a979080b2c55a)의 `assets/mhr_model.pt`에서 관절 이름과 부모 관계를 읽고 기본 자세를 계산합니다. 그 결과인 `mhr_rig.json`은 사용자 데이터 폴더에만 보관합니다. [별도 MHR 프로젝트의 Apache-2.0 고지](https://github.com/facebookresearch/MHR#license)를 이 모델이나 계산한 자료의 재배포 근거로 삼지 마세요. [SAM 약관](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/LICENSE)과 해당 배포본의 고지를 먼저 확인하세요.

## 설치와 실행

- [uv](https://github.com/astral-sh/uv)와 [Python](https://docs.python.org/3/license.html), [PyTorch · torchvision](https://pytorch.org/get-started/locally/), [NumPy](https://numpy.org/doc/stable/license.html), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [OpenCV](https://github.com/opencv/opencv-python#licensing) 등은 각 배포본의 라이선스와 고지를 따릅니다. 환경별 직접 의존성과 전이 의존성은 [env](env/)에 고정했습니다. `setup`으로 패키지를 받습니다.
- [NVIDIA CUDA](https://docs.nvidia.com/cuda/eula/index.html), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) 및 관련 라이브러리와 드라이버에는 별도 제품 약관이 적용됩니다. 특정 부품의 재배포 가능 여부를 따로 확인하세요. NVIDIA 드라이버는 사용자가 설치합니다.
- [Blender](https://www.blender.org/about/license/)와 [FFmpeg](https://ffmpeg.org/legal.html)는 사용자가 설치한 별도 실행 파일을 호출합니다. FFmpeg의 빌드 설정과 libx264에 따라 GPL 조건이 적용될 수 있습니다. OpenCV 휠에 동봉된 FFmpeg와 기타 공유 라이브러리의 고지도 확인하세요.
- [certifi](https://github.com/certifi/python-certifi/blob/master/LICENSE)와 [tqdm](https://github.com/tqdm/tqdm/blob/master/LICENCE)는 MPL-2.0 적용 파일을 포함합니다. 이들을 수정하거나 묶어 배포하려면 해당 파일의 소스 제공 요건과 동봉된 고지를 살펴보세요.
