<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
[English](README.md) · [한국어](README.ko.md) · 日本語 · [繁體中文](README.zh-TW.md)

# Video to Animation

動画に映った人の動きを、手元のPCでヒューマノイド用のFBXアニメーションに変換します。

1人だけ選ぶことも、同じシーンから最大9人まで同時に選ぶこともできます。1人につき移動ありFBXと移動なしFBXが出力され、複数人を選んだ場合は元のフォーメーションを保ったステージ全体のFBXも一緒に書き出されます。**体・指・表情**を選ぶと、指先や表情まで動くFBXと表情CSVが出力されます。

## 出力サンプル

左が元の動画、右が抽出した動きを基本のマネキンに適用した映像です。画像をクリックするとMP4ファイルが開きます。出典とライセンスは[CREDITS.md](CREDITS.md)に記載しています。

[![トリッキングをする人と、同じ動きをするマネキン](docs/media/tricking.webp)](docs/media/tricking.mp4)

### 5人のダンス

[![ダンスの練習をする5人と5体のマネキン](docs/media/bigstar-group.webp)](docs/media/bigstar-group.mp4)

元の動画: ["달빛소나타 안무 연습 영상 - 빅스타"](https://www.youtube.com/watch?v=T4vr8mA4hoY) · Brave Entertainment · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · 音声を除いて区間を切り出し、マネキンの映像を横に並べています。

### 指と表情

[![歌うように踊る人と、表情まで同じマネキン](docs/media/face-song.webp)](docs/media/face-song.mp4)

[![踊る人と、指の形まで同じマネキン](docs/media/fingers-dance.webp)](docs/media/fingers-dance.mp4)

**体・指・表情**を選んで変換した結果です。手と顔が見やすいように画面を切り出して拡大しています。元の動画はMixkitから取得しました。

### その他のアクション

元の動画はMixkitから取得しました。

[![白背景でのブレイキンとマネキン](docs/media/breaking-white.webp)](docs/media/breaking-white.mp4)

[![ピンクの照明の下でのブレイキンとマネキン](docs/media/breaking-pink.webp)](docs/media/breaking-pink.mp4)

[![砂浜で宙返りをする人とマネキン](docs/media/beach-flip.webp)](docs/media/beach-flip.mp4)

## 動作環境

- WindowsおよびLinux: CUDA Compute Capability 7.5以上のNVIDIA製GPU、およびバージョン580以上のドライバー。GPUメモリは6 GB以上を推奨します。
- Mac: Appleシリコン（M1以降）およびmacOS 15以降。Intel Macには対応していません。
- RAM 16 GB以上。
- 空きストレージ容量: セットアップ時にWindowsで約14 GiB、Linuxで約21 GiB、Macで約5 GiBが必要です。加えてモデルとソースコードに約3.8 GiB、600フレームの処理につき約16 GiBと一時領域が別途必要になります。
- ご自身のHugging Faceアカウントでアクセス承認を受けた[SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3)の利用権限。事前に[モデルの利用条件](THIRD_PARTY_NOTICES.md)をお読みください。
- [uv](https://docs.astral.sh/uv/getting-started/installation/)、[libx264を含むFFmpegとffprobe](https://ffmpeg.org/download.html)、[Blender 5.1以降](https://www.blender.org/download/)。Macでは[Homebrew](https://brew.sh/ja/)を使って`brew install uv ffmpeg`を実行すると最初の2つをインストールできます。Blenderは「アプリケーション」フォルダーに入れたあと、一度起動して閉じてください。インターネットからダウンロードしたアプリを初めて開く際、macOSの確認ダイアログが表示されるためです。

Windows 11 x64とWSL2（Ubuntu 24.04）はGTX 1660 SUPER搭載PCで、LinuxコンテナはNVIDIA L4環境で動作確認を行いました。RTXシリーズ搭載のWindowsや、単体のLinuxデスクトップPCでは未検証です。以前のビルドでは、PyTorchのGPUメモリ上限を4 GiBに制限したNVIDIA A10環境でも2段階のGPU処理を最後まで完了できました。MacはM3 Pro（18コアGPU、メモリ36 GB）搭載のMacBook Pro、macOS 27.2.1で検証しています。他のチップやメモリが少ないMacでは確認していません。Windows環境においてBlender 5.1.1、5.2.6、5.3.1で書き出したFBXのアニメーション結果はすべて同一でした。Mac環境ではBlender 5.2.2を使用しています。指と表情の抽出は、WindowsとこのMacで動作を確認しています。

## ダウンロード

```sh
git clone https://github.com/dogfooter8750/video-to-animation
cd video-to-animation
```

または、リポジトリ画面で**Code → Download ZIP**をクリックしてダウンロードし、展開してください。

## セットアップと起動

初回セットアップ時はインターネット接続が必要です。展開したソースフォルダーでターミナルを開いてください。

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

ブラウザーが自動で開きます。終了するときはターミナルでCtrl+Cを押してください。

モデルをダウンロードする前に画面だけ確認したい場合は、`setup --ui-only`と`start`を順に実行してから**サンプルを見る**をクリックしてください。

新しいバージョンに更新したあとは、`models`をもう一度実行してください。新しく必要になったファイルだけがダウンロードされます。

コーディングエージェントを使う場合は、[AGENT_SETUP.md](AGENT_SETUP.md)を読ませてください。フォルダーの構成、ログイン、動作確認の方法は[ガイド](docs/guide.ja.md)にまとめています。

## 動画の変換手順

1. **ファイルを選択**をクリックするか、利用許可のある動画をドロップしてください。5分以内・512 MiB以下のMP4、MOV、WebM、MKV、OGVファイルに対応しています。
2. タイムライン両端のハンドルを動かして変換する区間を決め、**人物を選ぶ**をクリックしてください。1回に変換できるのは最大20秒または600フレームまでです。
3. 追跡する人をクリックしてください。複数人をまとめて変換する場合は、続けて他の人もクリックします。クリックした位置で人が検出されなかった場合、開始前に選び直すかそのまま変換するかを確認する画面が出ます。
4. 指や表情も必要な場合は**体・指・表情**を選んでください。所要時間は約2倍になります。
5. まずは**2秒間テスト変換**を試すか、そのまま**変換を開始**をクリックしてください。処理中は進捗（%）と残り時間が表示されます。
6. 元の動画と結果を比較し、案内が出ているフレームを確認してからファイルを保存してください。

詳しくは[動画の準備](docs/guide.ja.md#動画の準備)と[複数人の変換](docs/guide.ja.md#複数人の変換)をご覧ください。

## 苦手な動き・制限事項

- 小さなジャンプは実際より低く出力されます。
- 素早い回転やシーンの切り替わり、人と人が交差する場面では、追跡する人を見失うことがあります。
- 隠れている手足や画面外に出た足の位置は推測で補われます。転がる動き、体が逆さまになる動き、手首の素早い動きなどは姿勢が崩れることがあります。
- 袖や体に隠れている手、素早く動いてブレている手、画面内で小さく映っている手は、指を読み取れないことがあります。読み取れなかった区間は、おおまかな手の形で補われます。
- 顔が小さく映っている区間、横や後ろを向いた区間、手や腕で隠れた区間では表情を読み取れません。舌の動きは読み取りません。
- 似た服装の人が複数いると、途中で人物の番号が入れ替わることがあります。画面上で案内された区間を確認してください。
- 処理にはかなりの時間がかかります。GTX 1660 SUPER（6 GiB）搭載のWindows PCで他の作業を並行しながら変換したところ、1人の4〜10秒の区間で8〜33分かかりました。5人の7.5秒の区間では計算だけで約60分かかっています。指と表情も取り出すと約2倍の時間がかかります。M3 Proでも同じく他の作業を並行した状態で、1人の2秒の区間（60fps）に約6分かかりました。

[実測時間](docs/measurements.ja.md)もあわせて参照してください。

## ファイルの扱い

動画のコピーと出力ファイルはこのPC内に保存されます。動画のURLを入力した場合も、このPCから対象サイトへ直接アクセスして取得します。**最近の作業**から**削除**をクリックすると、その作業用のコピーと出力結果が消去されます。最初に選んだ元の動画ファイルは消えません。

セキュリティに関する問題の報告方法は[SECURITY.md](SECURITY.md)に記載しています。

## ライセンス

このツール自体のコードは、商用利用を含め誰でも無料で利用できます。[GNU AGPL 3.0以降](LICENSE)が適用され、無保証です。

[NOTICE](NOTICE)には、適法に別途取得した記載のMeta製コンポーネントを、指定のプロジェクトコードと実行時に組み合わせて使用することを認めるAGPLv3第7条の追加許可が含まれています。この許可は同梱して配布することまで認めるものではなく、ソースコードの開示義務や著作者表示の義務も免除されません。[追加許可と関節テーブルの利用条件](THIRD_PARTY_NOTICES.md#additional-permission-for-run-time-combination)をご確認ください。この許可は、別途取得したSAM 3D BodyおよびDINOv3を実行時に組み合わせて使う場合にのみ適用されます。

- 改変したバージョンを配布する場合は、AGPLの条件に従い、そのバージョンの完全な対応するソースコードを受領者に提供してください。改変したバージョンをネットワークサービスとして提供する場合も、すべてのリモート利用者がそのバージョンのソースコードを無償で入手できるよう、わかりやすい場所にリンクを設置してください。元のリポジトリのURLを案内するだけでは、改変部分のソースコード開示義務を果たしたことにはなりません。
- [NOTICE](NOTICE)に記載されたAGPL第7条(b)の追加条件に従い、対象となる資料には以下の著作者表示を残してください。法的通知を表示する画面やライセンスページがある場合は、そこに記載してください。この表示のために新しい画面を作ったり、広告のような形式で出したりする必要はありません。

  > video-to-animation by dogfooter
  >
  > https://github.com/dogfooter8750/video-to-animation

- `blender/`には[GNU GPL 3.0以降](LICENSES/GPL-3.0-or-later.txt)が適用されます。`unity/`には[Apache-2.0](LICENSES/Apache-2.0.txt)が適用されます。別途取得するモデルやパッケージには、[各提供元の利用条件](THIRD_PARTY_NOTICES.md)が適用されます。
- このツールで作成した通常のFBXファイルや動画の出力結果には、上記のソースコード開示義務や著作者表示義務は発生しません。他者の動画、キャラクター、モデルを使用する際は、それぞれの権利や利用条件を別途確認してください。
- 変換したFBXにはマネキンが含まれています。頭部はGoogleの[GNM Head](https://github.com/google/gnm)（Apache-2.0）、手はMetaの[MHR](https://github.com/facebookresearch/MHR)（Apache-2.0）をもとに作成しています。顔はAIで作成したもので、実在の人物ではありません。このマネキンを配布する場合は、[NOTICE](NOTICE)に記載されたApache-2.0の法的通知を同梱してください。ご自身のキャラクターに移した動きや表情値は対象外です。
- このページに掲載している出力サンプル動画にはAGPLは適用されません。詳細は[CREDITS.md](CREDITS.md)をご確認ください。
