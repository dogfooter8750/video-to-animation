<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · 繁體中文

# Video to Animation

在自己的電腦上將影片裡的人物動作轉成 Humanoid（人形）FBX 動畫。

可選取一個人，或在同一鏡頭內選取最多 9 人。每個人都會產出含位移 FBX 與原地 FBX；選取多人時，還會額外輸出一份保留原有隊形的舞台 FBX。選擇**身體、手指、表情**時，輸出的 FBX 會包含手指動作與臉部表情，並另附一份表情 CSV。

## 成果影片

左側為原始影片，右側為套用轉換動作的基本人偶。點選圖片即可開啟 MP4 檔案。影片出處與授權條款請見 [CREDITS.md](CREDITS.md)。

[![做著相同 Tricking 動作的人物與人偶](docs/media/tricking.webp)](docs/media/tricking.mp4)

### 五人轉換

[![五人練舞畫面與五個人偶](docs/media/bigstar-group.webp)](docs/media/bigstar-group.mp4)

原始影片：["달빛소나타 안무 연습 영상 - 빅스타"](https://www.youtube.com/watch?v=T4vr8mA4hoY) · Brave Entertainment · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · 已移除音訊、裁切片段，並與人偶影片並排呈現。

### 手指與表情

[![像在唱歌般跳舞的人，以及連表情都相同的人偶](docs/media/face-song.webp)](docs/media/face-song.mp4)

[![跳舞的人，以及連手指形狀都相同的人偶](docs/media/fingers-dance.webp)](docs/media/fingers-dance.mp4)

選擇**身體、手指、表情**轉換的結果。為看清手部與臉部，已將畫面裁切放大。原始影片取自 Mixkit。

### 其他動作

原始影片取自 Mixkit。

[![白底背景下的霹靂舞與人偶](docs/media/breaking-white.webp)](docs/media/breaking-white.mp4)

[![粉紅燈光下的霹靂舞與人偶](docs/media/breaking-pink.webp)](docs/media/breaking-pink.mp4)

[![海邊空翻的人物與人偶](docs/media/beach-flip.webp)](docs/media/beach-flip.mp4)

## 系統需求

- Windows 與 Linux：CUDA 運算能力 7.5 以上的 NVIDIA 顯示卡，搭配 580 版以上的驅動程式。顯示記憶體建議 6 GB 以上。
- Mac：Apple 晶片（M1 以上）與 macOS 15 以上。不支援 Intel Mac。
- 記憶體（RAM）16 GB 以上。
- 可用磁碟空間：安裝時 Windows 約需 14 GiB、Linux 約需 21 GiB、Mac 約需 5 GiB。模型與原始碼約需 3.8 GiB，處理 600 個影格的工作另需約 16 GiB 及額外的暫存空間。
- 以個人 Hugging Face 帳號取得授權的 [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) 存取權限。請先閱讀[模型使用條款](THIRD_PARTY_NOTICES.md)。
- [uv](https://docs.astral.sh/uv/getting-started/installation/)、[含 libx264 的 FFmpeg 與 ffprobe](https://ffmpeg.org/download.html)、[Blender 5.1 以上](https://www.blender.org/download/)。在 Mac 上可透過 [Homebrew](https://brew.sh/zh-tw/) 執行 `brew install uv ffmpeg` 安裝前兩項。請將 Blender 放入「應用程式」資料夾後開啟一次再關閉；從網路下載的應用程式首次開啟時，macOS 會詢問是否允許執行。

Windows 11 x64 與 WSL2（Ubuntu 24.04）已在配備 GTX 1660 SUPER 的電腦上測試，Linux 容器已在配備 NVIDIA L4 的環境測試。尚未在配備 RTX 顯示卡的 Windows 或獨立的 Linux 桌上型電腦上測試。在先前的建置版本中，將 PyTorch 的顯示記憶體限制為 4 GiB 時，在 NVIDIA A10 上也能跑完兩個階段的 GPU 運算。Mac 已在配備 M3 Pro（18 核心 GPU、36 GB 記憶體）與 macOS 27.2.1 的 MacBook Pro 上測試，尚未測試其他晶片或記憶體較小的 Mac。在 Windows 上，以 Blender 5.1.1、5.2.6、5.3.1 產出的 FBX 動畫結果完全一致；Mac 測試則使用 Blender 5.2.2。手指與表情功能已在 Windows 與這台 Mac 上測試。

## 下載

```sh
git clone https://github.com/dogfooter8750/video-to-animation
cd video-to-animation
```

也可以在儲存庫頁面點選 **Code → Download ZIP** 下載並解壓縮。

## 安裝與啟動

首次安裝時須保持網路連線。請在原始碼資料夾開啟終端機。

### Windows PowerShell

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 setup
& "$env:LOCALAPPDATA\video-to-animation\env\body\Scripts\hf.exe" auth login
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 models
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 doctor
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 start
```

### Linux、WSL2、macOS

```sh
sh run.sh setup
"${VTA_HOME:-${XDG_DATA_HOME:-"$HOME/.local/share"}/video-to-animation}/env/body/bin/hf" auth login
sh run.sh models
sh run.sh doctor
sh run.sh start
```

瀏覽器會自動開啟。要結束程式時，請在終端機按 Ctrl+C。

若想在下載模型前先看看操作畫面，請依序執行 `setup --ui-only` 與 `start`，再點選**開啟範例**。

更新至新版後，請再執行一次 `models`，程式只會下載新增的必要檔案。

若使用寫程式的 AI 代理工具（Coding Agent），請讓它讀取 [AGENT_SETUP.md](AGENT_SETUP.md)。資料夾位置、登入方式與檢查步驟請見[使用指南](docs/guide.zh-TW.md)。

## 轉換影片

1. 點選**選擇檔案**，或拖曳有使用權限的影片放入。支援 5 分鐘以內、512 MiB 以下的 MP4、MOV、WebM、MKV、OGV 檔案。
2. 拖曳時間軸兩側的控制點選取要轉換的片段，接著點選**選取人物**。單次轉換上限為 20 秒或 600 個影格。
3. 點選要追蹤的人；若要同時轉換多人，請接著點選其他人。如果在點選位置找不到人物，開始前系統會詢問要重新選取還是直接轉換。
4. 若也需要手指與表情，請選擇**身體、手指、表情**。轉換時間約會增加為兩倍。
5. 可先點選**試轉 2 秒**測試，或直接點選**開始轉換**。轉換期間畫面會顯示進度百分比與剩餘時間。
6. 比對原始影片與轉換結果，檢查標記的影格後儲存檔案。

詳細說明請參考[準備影片](docs/guide.zh-TW.md#準備影片)與[轉換多人](docs/guide.zh-TW.md#轉換多人)。

## 目前的限制

- 短促跳躍的高度會比實際動作低。
- 快速旋轉、鏡頭切換或人物交錯而過時，可能會跟丟追蹤對象。
- 被遮擋的四肢與超出畫面外的腳部位置皆為推估結果。翻滾、倒立翻轉或快速轉動手腕的動作，姿勢可能會失準。
- 被袖子或身體遮擋、因快速移動而模糊，或在畫面中太小的手，可能無法讀到手指。這些區間會用大致的手形補上。
- 臉部在畫面中太小、轉向側面或背面，或被手或手臂遮擋的區間，無法讀到表情。舌頭的動作不會讀取。
- 若有多人穿著相似，中途人物編號可能會互換。請務必檢查畫面上標示的區間。
- 運算相當耗時。在配備 GTX 1660 SUPER（6 GiB）的 Windows 電腦上，於同時執行其他工作的情況下，轉換單人 4 至 10 秒的片段耗時 8 至 33 分鐘；五人 7.5 秒的片段光運算就花了約 60 分鐘。若一併擷取手指與表情，所需時間約為兩倍。在同樣有其他背景作業的 M3 Pro 上，轉換單人 2 秒片段（60 fps）約需 6 分鐘。

請參考[實測時間](docs/measurements.zh-TW.md)。

## 你的檔案

影片副本與轉換結果皆儲存在這台電腦上。若貼上影片網址，會由這台電腦直接從該網站下載。在**最近的工作**點選**刪除**，即可移除該工作的副本與結果，原先選取的原始影片檔則會保留。

回報資安問題的方式請見 [SECURITY.md](SECURITY.md)。

## 授權條款

任何人皆可免費使用本工具自身的原始碼，亦可用於商業用途。本工具採用 [GNU AGPL 3.0 以上版本](LICENSE)授權，不提供任何擔保。

[NOTICE](NOTICE) 包含依 AGPLv3 第 7 條授予的額外許可，允許已標記的專案原始碼在執行期間，與另行合法取得的指定 Meta 元件結合使用。此許可並未授權一併散布這些元件，亦不免除公開原始碼與標示作者的義務。請確認[額外許可與關節表使用條款](THIRD_PARTY_NOTICES.md#additional-permission-for-run-time-combination)。此許可僅適用於在執行期間搭配使用另行取得的 SAM 3D Body 與 DINOv3 之情況。

- 散布修改後的版本時，必須依 AGPL 條款向接收者提供該版本的完整對應原始碼。若透過網路將修改後的版本做為服務提供，也請設置醒目的連結，讓所有遠端使用者都能免費取得該版本的原始碼。僅提供原始儲存庫的網址，並不足以履行修改部分的原始碼公開義務。
- 依 [NOTICE](NOTICE) 中的 AGPL 第 7(b) 條附加條款，請在涵蓋的資料中保留下方的作者標示。若軟體設有顯示法律聲明或授權條款的畫面與頁面，請將標示保留於該處，無須為此另開新畫面或以廣告形式呈現。

  > video-to-animation by dogfooter
  >
  > https://github.com/dogfooter8750/video-to-animation

- `blender/` 適用 [GNU GPL 3.0 以上版本](LICENSES/GPL-3.0-or-later.txt)。`unity/` 適用 [Apache-2.0](LICENSES/Apache-2.0.txt)。另行下載的模型與套件則適用[各提供者的條款](THIRD_PARTY_NOTICES.md)。
- 使用本工具產出的一般 FBX 與影片成果，不受上述公開原始碼與標示作者義務的約束。使用他人的影片、角色或模型時，請自行確認該素材的權利與使用條款。
- 轉換出的 FBX 內含人偶。頭部以 Google 的 [GNM Head](https://github.com/google/gnm)（Apache-2.0）為基礎製作，雙手以 Meta 的 [MHR](https://github.com/facebookresearch/MHR)（Apache-2.0）為基礎製作。臉部由 AI 生成，並非真實人物。散布該人偶時，請一併附上 [NOTICE](NOTICE) 所載的 Apache-2.0 聲明。套用至自有角色的動作與表情數值則不受此限。
- 本頁上方的成果影片不適用 AGPL 授權，詳情請見 [CREDITS.md](CREDITS.md)。
