# Encore Moment 아키텍처 다이어그램 작성 가이드

**Encore Moment는 영상을 함께 보는 사람들의 웃음·비명·놀람·환호·박수를 감지하고, 그 순간 전후의 관객 영상을 PC에 하이라이트로 저장하는 데스크톱 앱이다.** V1은 원격 서버가 반응을 찾고 V2는 사용자 PC가 찾는다. 두 버전 모두 카메라가 켜져 있는 동안 PC에 최근 영상을 보관한다. 추론기가 “언제 어떤 반응이 있었는지” 알려주면 PC가 그 시간대의 영상과 소리를 골라 클립을 만든다.

## 클라이언트와 서버의 관계

### 처음 공유한 설계도 · Submission B 원본

![Encore Moment 최초 설계도. 왼쪽은 관객 카메라와 마이크, GStreamer 버퍼가 있는 데스크톱 PC다. 오른쪽 서버는 분석용 입력을 받고 OPEN·UPDATE·FINAL 녹화 신호를 PC로 돌려준다.](../images/system-architecture.svg)

[원본 SVG를 크게 열기](../images/system-architecture.svg)

원본 그림은 **PC → 서버**와 **서버 → PC** 두 화살표에서 시작해 읽는다. 데스크톱은 관객의 소리와 선별한 카메라 프레임을 보내고, 서버는 반응의 종류와 녹화 시각을 돌려준다. 카메라가 켜진 동안의 관객 영상은 왼쪽 PC의 GStreamer 버퍼에 쌓인다. 녹화 신호가 도착하면 PC가 그 구간을 골라 저장한다.

| 위치·역할 | 원본에 표시한 설계 | 현재 구현에서 찾을 곳 |
|---|---|---|
| PC의 센서·버퍼·클립 | Qt for Python(PySide6), 카메라·마이크, GStreamer 롤링 버퍼, FFmpeg 내보내기, SQLite 클립 인덱스 | 1·2절. 기본 WebM은 GStreamer가 만들고 FFmpeg는 선택한 클립을 MP4로 내보낸다. 저장된 클립 목록은 JSON, 세션·이벤트 수신 로그는 클라이언트 SQLite다. |
| 서버 수신·작업 전달 | FastAPI WebSocket → Redis Streams 추론 작업 큐 | 1절·4.1절. V1의 수신기는 Python `asyncio`와 `websockets`다. AWS 배포에서는 세션 서버가 점수 계산 작업을 **Redis Streams**에 넣고, GPU 추론 워커 Pod가 꺼내 처리한다(`server/encore_server/score_queue.py`). |
| 반응 감지·반환 | TensorFlow·YAMNet과 MediaPipe Face Landmarker → 웃음·비명·헉 소리 → OPEN·UPDATE·FINAL | 1~3절. V1은 AST+LoRA와 YuNet+ConvNeXt, V2는 YAMNet과 MediaPipe 기반 분류기를 쓴다. 두 버전 모두 웃음·비명·헉 소리·환호·박수 신호를 동일한 이벤트 형식으로 전달한다. |
| 서버 이력 | PostgreSQL 이벤트 기록, 선택적 Amazon RDS for PostgreSQL에 FINAL 메타데이터 | 4.1·4.3절. 서버 이력을 켜면 SQLite 전송 대기열을 거쳐 PostgreSQL에 FINAL 한 건을 남긴다. AWS 배포는 이력을 켜고 비공개 Amazon RDS for PostgreSQL에 기록한다. 이전 RunPod 검증에서는 서버 이력을 껐다. |
| 배포 | 초기 목표는 Amazon EC2의 Docker Compose, 클러스터 목표는 Kubernetes | 4절. **현재 V1은 AWS EC2 GPU 인스턴스 위의 K3s**에서 동작한다(4.1절). 처음 GPU 시험을 한 RunPod 경로(4.2절)와 Docker Compose·Kubernetes 구성(4.3절)도 함께 표시했다. |

### 현재 V1 · 한 이벤트가 클립이 되는 순서

```mermaid
sequenceDiagram
    participant PC as 관객 PC · 카메라와 데스크톱 앱
    participant BUF as 같은 PC · GStreamer와 로컬 디스크
    participant GPU as 원격 V1 · AWS EC2 GPU 추론 서버
    PC->>BUF: 카메라가 켜진 동안 영상과 마이크 소리 보관
    PC->>GPU: WebSocket으로 WebP 이미지와 Opus 음성 전송
    GPU->>GPU: AST와 얼굴 모델의 점수로 반응 판정
    GPU-->>PC: OPEN · 이벤트 ID와 첫 촬영 시각
    PC->>BUF: 트리거 이전 15초부터 저장 구간 보호
    opt 같은 반응이 다시 감지됨
        GPU-->>PC: UPDATE · 같은 ID와 재감지 시각
        PC->>BUF: 저장 종료 시각 연장
    end
    GPU-->>PC: FINAL · 감지 종료
    BUF->>BUF: 사후 구간까지 확보해 WebM과 클립 목록 저장
```

이 그림은 V1의 전체 동작을 설명한다. 현재 V1 서버는 AWS에서 동작한다(4.1절). 지금까지의 측정값(WebSocket 왕복, 추론 시간)은 이전 GPU 호스트인 RunPod에서 잰 것이며 4.2절에 그대로 남겼다. AWS 기준 측정은 이후 갱신한다. **V2에서는 데스크톱 앱이 직접 반응을 판정한다.** 앱 안의 큐를 통해 PCM과 RGB 프레임을 CPU 추론 워커에 전달하고, 돌아온 이벤트의 촬영 시각으로 GStreamer 버퍼에서 클립을 만든다.

[팀 공유용 아키텍처 PDF · 8쪽 · 2026-12-01 기준](Encore_Moment_Team_Architecture.pdf)

**아키텍처 그림**
[V1 서버형 PNG](../images/architecture-v1-runtime.png) · [V2 온디바이스 PNG](../images/architecture-v2-runtime.png) · [12월 1일 배포 구성 PNG](deployment.png) · [12월 1일 draw.io 편집본](encore-moment.drawio)

**실험 기준일** 2026-12-01 · 팀 main에 [구현 PR #88](https://github.com/SWE-encore/encoremoment/pull/88)이 병합됐다. V1 RunPod 시험과 V2 로컬 실모델 시험 결과를 원본 설계도와 함께 수록했다.

| 그림에 붙일 상태 | 의미와 적용 범위 |
|---|---|
| 팀 main | V1·V2 추론기, 팀의 Kaggle 학습 코드, V1 WebP·Opus 협상, PC의 WebM 생성, 서버 PostgreSQL 이력(AWS에서는 항상 Amazon RDS에 기록), 기본 Compose·Kubernetes 구성 |
| 팀 main · PR #88 병합 | 클라이언트 SQLite 세션 로그, WebP Q80·Q75 선택, 파인튜닝 V1용 Docker 이미지 타깃과 Compose·Kubernetes 설정 |
| RunPod 실증 | 팀 가중치를 올린 RunPod의 V1 서비스가 시작됐다. 사운드 워커는 GPU, 얼굴 워커는 CPU에서 동작했다. 상세 검증 결과는 4.2절을 따른다. |
| 컨테이너 배포 구성 | Compose·Kubernetes 설정은 렌더링 검증을 마쳤다. |
| AWS 배포 · PR #93 병합 | CloudFormation으로 EC2 GPU 인스턴스, K3s, Redis Streams, 비공개 RDS PostgreSQL을 구성한다. 롤아웃 스크립트가 클러스터 안에서 웃음 FINAL을 확인하고 같은 FINAL을 RDS에서 TLS로 다시 읽는다. 상세는 4.1절과 [`deploy/aws-v1/README.md`](../../deploy/aws-v1/README.md). |

## 1. V1 — 원격 서버가 감지하고 PC가 저장한다

관객 카메라에서 나온 영상은 PC 안에서 두 방향으로 흐른다. **녹화 경로**는 클립을 만들 수 있는 영상을 디스크에 남긴다. **분석 경로**는 작은 카메라 이미지와 마이크 음성을 압축해 서버에 보낸다. 서버 응답에는 이벤트와 시각이 들어간다. 사진이나 완성된 영상의 반환 경로는 없다.

```mermaid
flowchart TB
    subgraph PC["사용자 PC · Qt for Python (PySide6)"]
        cap["관객 카메라와 마이크"]
        ring["GStreamer · 로컬 롤링 버퍼"]
        enc["Pillow WebP · libopus"]
        ctl["세션 수신기 · 클립 구간 계산"]
        mux["GStreamer webmmux"]
        clip[("로컬 WebM · JSON 클립 목록")]
        logdb[("SQLite · 세션 로그")]
        cap -->|카메라 영상과 마이크 PCM| ring
        cap -->|분석용 이미지와 음성| enc
        ring -->|해당 시각의 미디어| mux
        ctl -->|저장 구간| mux
        ctl -->|수락한 이벤트 리비전| logdb
        mux --> clip
    end
    subgraph SRV["V1 원격 추론 서버"]
        api["Python asyncio · websockets"]
        ast["소리 · AST + LoRA"]
        face["얼굴 · YuNet + ConvNeXt-Tiny"]
        judge["EM-11 · 반응별 판정"]
        outbox[("SQLite · FINAL 전송 대기열")]
        api -->|PCM| ast
        api -->|RGB 이미지| face
        ast -->|반응별 소리 점수| judge
        face -->|웃음·놀람 표정 점수| judge
        judge -.->|이력 사용 시 FINAL| outbox
    end
    subgraph TRAIN["Kaggle Notebooks · 오프라인 학습"]
        ta["FSD50K 등 · AST에 LoRA 적용"]
        tf["FER+ 등 · ConvNeXt-Tiny 학습"]
    end
    ta -.->|ast-lora.safetensors| ast
    tf -.->|convnext.onnx| face
    enc -->|WebSocket · 압축 미디어| api
    judge -->|같은 WebSocket · 이벤트와 촬영 시각| ctl
    outbox -.->|커밋 확인 후 대기열에서 제거| pg[("PostgreSQL · 최종 이벤트")]
```

**촬영과 전송의 해상도가 다르다.** GStreamer 카메라 파이프라인은 640×360·최대 10 fps에서 분기한다. 녹화 쪽은 VP8을 약 1초짜리 디스크 조각에 쓰고, 분석 쪽은 320×180 RGB 이미지를 만든다. V1 클라이언트의 `--profile v1`은 WebP Q87과 16 kHz 모노 Opus 24 kbps를 요청한다. 호환되는 조합을 협상하며 이미지에는 JPEG Q85 또는 RGB, 오디오에는 PCM16 대체 경로가 있다. 마이크 청크에 같은 시간대의 최신 카메라 샘플을 실을 수 있으며, 카메라 샘플이 없어도 음성은 보낼 수 있다.

## 2. V2 — 같은 PC 안에서 감지부터 저장까지 끝난다

V2는 V1과 같은 세션 규약과 클립 생성기를 쓴다. `--profile v2`로 실행하면 앱 안의 큐에 PCM 청크와 같은 시간대의 RGB 프레임을 넣는다. 프레임이 없으면 음성만 넣는다. 추론 중인 청크 외에 두 개까지 대기할 수 있고, 큐가 차면 가장 오래 기다린 청크를 새 청크로 대체한다. 반응 이벤트도 메모리로 돌아오므로 분석 미디어의 외부 업로드는 **0 B**다. 기존 `--local-server device` 명령도 이 경로를 사용한다.

```mermaid
flowchart TB
    subgraph PC["사용자 PC · V2 온디바이스"]
        subgraph APP["데스크톱 앱 · PySide6와 GStreamer"]
            cap["카메라와 마이크"]
            ring["로컬 롤링 버퍼"]
            rx["세션 수신기"]
            export["GStreamer · 클립 내보내기"]
            files[("WebM · JSON 클립 목록")]
            db[("SQLite · 세션 로그")]
            cap --> ring
            ring -->|촬영 미디어| export
            rx -->|클립 구간| export
            rx -->|이벤트 리비전| db
            export --> files
            q["분석 큐 · 최대 2개 대기"]
            audio["CPU 추론 워커 · YAMNet과 학습된 분류층"]
            rule["EM-11 · 반응별 판정"]
            cap -->|PCM16과 선택적 RGB| q
            q -->|PCM16| audio
            audio --> rule
            rule -->|event_update| rx
        end
        face["얼굴 분석 프로세스 · MediaPipe와 NumPy 분류기"]
        q -->|RGB| face
        face --> rule
    end
    subgraph TRAIN["Kaggle Notebooks · 오프라인 학습"]
        ta["FSD50K · YAMNet 분류층 학습"]
        tf["FER+ 등 · 표정과 자세 분류기 학습"]
    end
    ta -.->|yamnet-head| audio
    tf -.->|mediapipe-head.json| face
```

### V2 실모델로 로컬 클립 저장 확인 · 2026-12-01

Pavel의 Kaggle 노트북 3에서 `export/yamnet-head.tar.gz`, 노트북 6에서 `models/mediapipe-head.json`을 받았다. `server/tools/model_folder.py device`로 YAMNet SavedModel 전체, 공개 Face Landmarker, 팀 얼굴 분류기의 SHA-256을 대조했다. 세 값 모두 `DEVICE.files`와 일치했다. 두 모델은 로컬 CPU에서 실행했다. 아래 수치는 12월 1일 당시의 루프백 WebSocket 실행에서 얻었다.

| 확인한 경로 | 실제 결과 |
|---|---|
| 앱의 `--local-server device` 시작 → 녹음된 웃음 입력 | 웃음 한 건이 OPEN → UPDATE → FINAL로 끝났다. 오디오 청크 24개를 전송했고 드롭은 0개였다. |
| 10 fps·25 fps 고정 얼굴(FEI) 및 웃음(Deeply) → 루프백 WebSocket → PC | 두 입력을 각각 재생했다. 각 실행에서 87개 분석 창 모두 얼굴을 검출했고 오디오 드롭은 0개였다. PC SQLite에 같은 웃음 이벤트의 OPEN·UPDATE·FINAL 세 리비전이 남았다. |
| GStreamer 저장·재생 | 각 실행에서 선택한 30초 구간 전체를 담은 `ready` 클립 1개를 저장하고 VP8 영상과 Opus 음성을 디코딩했다. 편집 여유 구간을 포함한 파일 길이는 10 fps 입력에서 39.730초, 25 fps에서 39.746초였다. |
| 25 fps 카메라와 실제 입력 중단 | 수정 전에는 25 fps를 10 fps로 낮출 때 프레임 간격이 80 ms와 120 ms를 오가며 30초에 20 ms 공백 150개가 기록됐다. 수정 후 같은 25 fps 입력의 공백은 0개다. 실제로 1초 동안 입력 프레임을 보내지 않은 대조 시험에서는 그 공백을 보존했다. |
| 재생 호환성 및 시연 장비 | FFmpeg 8.0.1은 최초 10 fps 파일에서 Opus 패킷 1,985개를 모두 디코딩했다(오류 0개). 파일 끝 헤더 경고는 별도로 생성한 기준 WebM에서도 재현됐고, 파서를 켜고 끈 두 실행의 PCM 체크섬이 일치했다. 실제 발표용 웹캠과 마이크 조합은 현장 확인이 남았다. |

이 결과는 재생 입력 한 건의 통합 시험이다. 군중 환경에서의 검출률과 각 모델의 별도 평가 수치는 6절과 모델 평가 문서를 참조한다.

### 두 버전이 공유하는 메시지와 클립 규칙

| 출발 → 도착 | 메시지 또는 데이터 | 그림에서 전달할 의미 |
|---|---|---|
| PC → 추론기 | `audio_chunk` 및 선택적 카메라 이미지 | V1은 WebSocket 바이너리로, V2는 앱 안의 2청크 큐로 미디어를 전달한다. 분석 창은 0.975초이고 다음 창의 시작 간격은 0.48초다. |
| PC → 추론기 | `control_update`, `playback_anchor` | 센서·에코 제거 상태, 재생 위치·속도와 촬영 시각의 대응을 전달한다. |
| 추론기 → PC | `event_update` | 녹화 수명주기는 `OPEN → UPDATE(0회 이상) → FINAL`. 이벤트 ID, 리비전, 반응, 강도, 촬영·재감지 시각을 전달한다. 세션 커서는 재접속 후 이벤트를 이어 받는 데 쓰인다. |
| 추론기 → PC | `control_ack`, `demo_scores` | 각각 제어 적용 확인과 UI용 실시간 점수다. |
| PC 디스크 → 클립 내보내기 | VP8 영상 조각과 활성 마이크의 PCM | 기본 보관 목표는 최근 35초다. 클립에 필요한 조각은 내보내기가 끝날 때까지 유지한다. |

모델은 반응마다 다른 기준을 쓴다. 강한 소리만으로 이벤트를 열 수 있고, 약한 소리는 최근 5초 안의 해당 표정이 뒷받침하면 이벤트를 열 수 있다. 웃음·환호·박수에는 웃는 표정, 비명·헉 소리에는 놀란 표정을 사용한다.

**시간 예시.** 촬영 1분 40초에 웃음이 처음 감지되면 기본 클립 구간은 **1분 25초부터 1분 50초까지**다. 1분 44초에 같은 이벤트가 다시 트리거되면 종료 시각은 **1분 54초**로 연장된다. `FINAL`은 감지 종료를 뜻한다. PC는 클립의 사후 구간까지 촬영한 뒤 WebM을 완성한다. 한 클립은 최대 1분 30초다. 반응이 더 길면 이어지는 클립이 앞 클립이 끝난 지점부터 시작하고, 이어지는 클립은 최소 15초다.

## 3. 학습 데이터에서 배포 모델까지

Kaggle은 **오프라인 학습 환경**이다. 각 버전 그림 위에 얇은 학습 영역을 놓고, 아래 표의 한 행을 하나의 흐름으로 그린다. 화살표는 데이터셋 → Kaggle 노트북 → 내보낸 파일 → 해당 런타임 모델 순이다. 실시간 카메라나 마이크에서 Kaggle로 가는 연결은 없다.

| 추론 위치와 입력 | 데이터셋 | Kaggle 노트북에서 학습한 부분 | 배포 파일과 추론 라이브러리 |
|---|---|---|---|
| V1 서버 · 소리 | FSD50K, 추가 Freesound 헉 소리, VocalSound. Zeroth-Korean 음성은 배경 증강에 사용 | 노트북 4 `em11-ast-finetune.ipynb`. Audio Spectrogram Transformer(AST)의 query·value에 LoRA(Low-Rank Adaptation)를 적용하고 출력 분류층도 학습 | 기본 AST 폴더 `ast/` + `ast-lora.safetensors`. PyTorch, torchaudio, Hugging Face Transformers, Safetensors, NumPy. V1 배포 설정은 NVIDIA CUDA 사용 |
| V1 서버 · 얼굴 | FER2013 이미지와 FER+ 라벨, CelebA, RAVDESS, GRID | 노트북 5 `em-face-convnext.ipynb`. 공개 OpenCV YuNet으로 얼굴을 잘라 PyTorch·timm의 ConvNeXt-Tiny 전체를 8에포크 학습 | 공개 `yunet.onnx` + 학습된 `convnext.onnx`. OpenCV와 ONNX Runtime. 현재 V1 배포 설정에서 얼굴 추론은 CPU |
| V2 PC · 소리 | FSD50K 개발 세트 | 노트북 3 `em11-finetune.ipynb`. Google YAMNet의 임베딩을 입력받는 마지막 분류층을 14에포크 학습 | `yamnet-head/` TensorFlow SavedModel. TensorFlow, TensorFlow Hub, tf-keras, NumPy. CPU 실행 |
| V2 PC · 얼굴 | V1과 동일한 네 얼굴 데이터셋과 분할 | 노트북 6 `em-face-mediapipe.ipynb`. 공개 Google MediaPipe Face Landmarker의 표정 계수 52개와 머리 자세값 3개로 55→32→2 분류기를 60에포크 학습 | 공개 `face_landmarker.task` + 학습된 `mediapipe-head.json`. MediaPipe Tasks와 NumPy. CPU 실행 |

**Pavel의 Kaggle 노트북**

[1 · 데이터 준비](https://www.kaggle.com/code/skydish/modelcomparison-prepare) · [2 · 기존 모델 비교](https://www.kaggle.com/code/skydish/modelcomparison-compare) · [3 · V2 YAMNet와 배포 파일](https://www.kaggle.com/code/skydish/final-run-yamnet/output) · [4 · V1 AST](https://www.kaggle.com/code/skydish/ast-final-run) · [5 · V1 ConvNeXt](https://www.kaggle.com/code/skydish/convnext-finetuning) · [6 · V2 MediaPipe와 배포 파일](https://www.kaggle.com/code/skydish/mediapipe-finetuning/output)

`server/tools/model_folder.py`가 공개 모델과 팀 학습 결과를 모아 `models-server/` 또는 `models-device/` 폴더를 구성한다. `encore_server.profiles`는 지정된 파일과 고정된 SHA-256 해시를 검사하고 모델을 연다. Git에는 학습 노트북·실행 코드·기대 해시가 있다. 가중치 파일은 배포 환경에 별도로 공급한다. 이번 V1 실증용 묶음에는 팀 노트북 4·5의 두 파일, 공개 AST의 가중치와 설정 두 개, 공개 YuNet이 들어 있다. 6개 파일 합계는 **458,944,865 B(약 459 MB)**다. 배포 준비 단계에서 로컬 묶음이 서버 프로필의 파일·해시 검사를 통과했다.

## 4. 배포 — AWS V1 배포, RunPod 실증 경로, 컨테이너 배포 구성

### 4.1 AWS에서 V1을 실행하는 구성 (현재)

서울 리전(`ap-northeast-2`)의 CloudFormation 스택 `encore-v1` 하나가 V1 전체를 만든다. GPU 인스턴스에는 **인바운드 포트가 없다.** 배포와 발표 PC의 접속은 모두 AWS Systems Manager(SSM)를 거친다.

```mermaid
flowchart TB
    subgraph DESK["발표 PC"]
        client["Encore 데스크톱 · WebSocket"]
        clip["카메라 롤링 버퍼 · 로컬 WebM"]
    end
    subgraph AWS["AWS 서울 리전 · CloudFormation 스택 encore-v1"]
        subgraph EC2["EC2 g4dn.xlarge · NVIDIA T4 · K3s"]
            server["encore-server Pod · 세션·융합·FINAL 커밋"]
            redis[("encore-redis · Redis Streams")]
            worker["encore-inference Pod · GPU<br/>AST + LoRA · YuNet + ConvNeXt"]
            server -->|점수 계산 작업| redis
            redis --> worker
            worker -->|점수| redis
            redis --> server
        end
        rds[("Amazon RDS PostgreSQL · 비공개 · TLS 검증")]
        s3["S3 · 릴리스 묶음"]
        sm["Secrets Manager · DB 비밀번호"]
        server -.->|SQLite outbox 경유 FINAL| rds
        s3 -->|소스·모델·스모크 파일| EC2
        sm -->|실행용 비밀번호만| EC2
    end
    client -.->|SSM 포트 포워딩 안의 WebSocket · WebP와 Opus| server
    server -.->|이벤트와 촬영 시각| client
    client -->|이벤트 구간| clip
```

| 구성 요소 | 설정 |
|---|---|
| GPU 인스턴스 | 기본 `g4dn.xlarge`(NVIDIA T4), `g5.xlarge`·`g6.xlarge` 선택 가능. Ubuntu GPU Deep Learning AMI, 암호화된 160 GB gp3 |
| Kubernetes | K3s 단일 노드, NVIDIA device plugin, 네임스페이스 `encore-v1`. `encore-server`·`encore-redis`·`encore-inference` 세 Deployment |
| 작업 큐 | Redis Streams. 비밀번호 사용, 디스크 저장 없음, NetworkPolicy로 두 Pod에서만 접근 |
| 이벤트 이력 | Amazon RDS for PostgreSQL `db.t4g.micro`, 비공개, 인스턴스에서만 5432 접근. 앱 계정 `encore_app`은 `SELECT, INSERT`만 가진다 |
| 배포 | `provision.py`가 스택을 만들고, `rollout.py`가 커밋된 HEAD와 모델을 S3에 올린 뒤 SSM으로 `bootstrap-node.sh`를 실행한다 |
| 배포 후 확인 | 클러스터 안에서 웃음 WAV를 보내 `ast-lora`의 FINAL을 받고, 같은 FINAL을 RDS에서 TLS 검증 연결로 다시 읽는다(`verify.py`) |

배포 절차와 발표 PC 접속 명령은 [`deploy/aws-v1/README.md`](../../deploy/aws-v1/README.md)에 있다.

### 4.2 RunPod에서 V1을 처음 실행한 경로 (이전 GPU 호스트)

아래 측정값은 AWS로 옮기기 전 RunPod에서 잰 것이다. AWS 기준 측정으로 바꿀 때까지 그대로 둔다.


Kaggle에서 학습한 AST 어댑터와 얼굴 모델은 JupyterLab으로 Pod에 업로드했다. 공개 AST 기본 모델과 설정은 Pod에서 Hugging Face의 고정 리비전으로 내려받았다. 모델 배포는 사전 작업이고, 카메라·마이크 샘플 전송은 앱 실행 중에 일어난다. 점선은 실제 발표용 PC에서 검증이 남은 SSH 터널 경로다.

```mermaid
flowchart TB
    subgraph DESK["사용자 PC"]
        weights["팀 학습 산출물 · AST LoRA와 ConvNeXt"]
        client["Encore 데스크톱 · WebSocket"]
        clip["카메라 롤링 버퍼 · 로컬 WebM"]
    end
    subgraph HOST["RunPod GPU Pod · NVIDIA RTX 4000 Ada"]
        disk["/workspace · 50 GB 볼륨"]
        service["encore_server · server 프로필"]
        sound["AST + LoRA · PyTorch CUDA"]
        face["YuNet + ConvNeXt-Tiny · OpenCV와 ONNX Runtime"]
        rule["EM-11 · 반응별 판정"]
        disk --> sound
        disk --> face
        service -->|모노 PCM| sound
        service -->|RGB 이미지| face
        sound --> rule
        face --> rule
    end
    weights -->|JupyterLab 웹 업로드| disk
    hf["Hugging Face · 공개 AST"] -->|Pod에서 고정 리비전 다운로드| disk
    client -.->|OpenSSH 터널 안의 WebSocket · WebP와 Opus| service
    rule -.->|같은 연결 · 이벤트와 촬영 시각| client
    client -->|이벤트 구간| clip
```

| 단계 | 확인한 내용 |
|---|---|
| Pod와 GPU | EU-RO-1의 NVIDIA RTX 4000 Ada 1장. `nvidia-smi` 표시 메모리는 20,475 MiB였다. 기존 50 GB 볼륨이 `/workspace`에 연결되어 있었다. |
| 코드와 모델 | `/workspace/encore-v1-0374933`에서 세션 서버·AST·얼굴 워커용 Python 가상환경 세 개로 직접 실행했다. Pod의 `ast-lora.safetensors`와 `convnext.onnx`는 서버 프로필의 기대 SHA-256과 일치했다. |
| 실시간 통신과 저장 | Pod 내부 루프백으로 V1 서버에 접속했다. `/livez`와 `/readyz` 모두 HTTP 200을 반환했다. AST는 PyTorch CUDA `cuda:0`, YuNet·ConvNeXt는 OpenCV·ONNX Runtime CPU로 동작했다. |
| 서버 이력 | 이번 Pod는 `--record-history` 없이 실행했다. PostgreSQL 쓰기 검증은 별도 환경에서 수행한 결과로 6절에 기록했다. |

**Pod 내부 실측.** 고정 얼굴 이미지(FEI)와 실제 웃음 소리(Deeply)를 합친 12초 입력을 WebSocket으로 보냈다. 다음 수치는 클라이언트가 보낸 바이너리 메시지 본문 합계다. TCP·TLS 등 네트워크 오버헤드는 제외했다.

| 전송 형식 | 업로드 | 오디오 드롭 | 얼굴이 검출된 분석 창 | 웃음 이벤트 |
|---|---:|---:|---:|---|
| RGB + PCM16 | 4,537,091 B | 0 | 23/23 | OPEN → UPDATE → FINAL |
| JPEG Q85 + PCM16 | 540,587 B | 0 | 23/23 | OPEN → UPDATE → FINAL |
| WebP Q87 + Opus 24 kbps | 96,984 B | 0 | 18/23 | OPEN → UPDATE → FINAL |

각 실행에서 카메라 이미지 24개를 전송했고 분석 창은 23개였다. 이 입력에서 WebP·Opus는 RGB·PCM16 대비 **97.86%**, JPEG·PCM16 대비 **82.06%** 적은 바이트를 보냈다. 얼굴 수치는 분석 창에서 검출 플래그가 켜진 횟수다. 관객의 표정 분류 정확도와는 측정 단위가 다르다. WebP·Opus 실행의 서버 내부 추론 중앙값은 소리 **13.5 ms**, 얼굴 **46.2 ms**였다. 오디오만 보낸 별도 시험에서도 웃음 이벤트가 FINAL로 한 번 종료됐고, 재접속과 중복 메시지 처리 검사가 통과했다.

**발표 PC에서 남은 확인.** PC는 OpenSSH 로컬 포트 포워딩을 통해 Pod 루프백의 WebSocket 서비스에 접속하고, 돌아온 이벤트 시각으로 PC의 원본을 잘라 WebM을 저장한다. 로컬 GStreamer는 raw·MJPEG 카메라 입력에서 클립 생성·디코딩·저장 시험을 각각 통과했다. 실제 발표용 PC에서 이 Pod까지 터널을 열어 카메라·마이크를 전송하고 WebM을 저장하는 전체 경로는 별도로 확인해야 한다.

**재시작.** Pod에서 다음 명령을 실행한 후 서비스의 `/readyz` 응답을 확인한다.

```sh
bash /workspace/encore-v1-0374933/validation/start-v1.sh
```

### 4.3 Docker Compose와 Kubernetes

두 배포 방식은 같은 이미지를 실행하는 선택지다. **A**는 한 대의 Linux GPU 호스트에 올리는 구성이고, **B**는 GPU 노드가 있는 클러스터에 올리는 구성이다. 실선은 각 배포 방식의 구성 관계, 점선은 선택한 배포 방식·이력 기능에 따라 사용하는 연결이다.

```mermaid
flowchart TB
    image["Docker 이미지 · encoremoment-server:v1"]
    subgraph A["A · 단일 GPU 호스트"]
        compose["Docker Engine · Docker Compose"]
        container["V1 서버 컨테이너"]
        bind["읽기 전용 모델 폴더"]
        compose --> container
        bind -->|모델 파일| container
    end
    subgraph B["B · Kubernetes GPU 클러스터"]
        ks["kubectl · Kustomize"]
        pod["Deployment · 서버 Pod 한 개"]
        svc["ClusterIP Service"]
        pvc["모델 PersistentVolumeClaim"]
        ks --> pod
        svc -->|WebSocket| pod
        pvc -->|읽기 전용 모델| pod
    end
    image -.->|A에서 실행| container
    image -.->|B에서 실행| pod
    container -.->|이력 활성화 시| out["서버 SQLite outbox"]
    pod -.->|이력 활성화 시| out
    out -->|Psycopg 3| pg[("PostgreSQL · Amazon RDS 선택 가능")]
```

| 배포 요소 | 실제 제품·설정 | 그림에 표시할 내용 |
|---|---|---|
| 기본 배포 | Docker Compose `deploy/compose.yaml` · Kubernetes `deploy/k8s/` | 팀 main에 있다. Compose 기본은 음량 기반 시험 모델, Kubernetes 기본은 기존 YAMNet·MediaPipe 구성이다. |
| V1 컨테이너 | Dockerfile 다단계 빌드의 `v1` 타깃 · Python 3.12 · NVIDIA GPU · PyTorch CUDA · OpenCV/ONNX Runtime CPU | AST와 얼굴 워커의 Python 환경을 분리한다. 세션 서비스와 워커는 같은 배포 단위 안에 둔다. |
| Compose V1 | `deploy/compose.v1.yaml` · NVIDIA Container Runtime · 읽기 전용 bind mount | GPU 1개를 요청한다. 호스트의 루프백 8876을 컨테이너 8765에 연결한다. 선택 구성 `deploy/compose.history.yaml`은 시험용 PostgreSQL과 영구 볼륨을 추가한다. |
| Kubernetes V1 | `deploy/k8s-v1/` · NVIDIA device plugin · Deployment · Pod · ClusterIP Service · PersistentVolumeClaim(PVC) · ConfigMap · NetworkPolicy | 세션과 재생 커서가 프로세스 메모리에 있어 현재 복제본은 1개다. 시험 구성은 `kubectl port-forward`로 연결한다. `/livez`, `/readyz`가 기동·상태 검사를 지원한다. |
| 서버 이력 | `deploy/k8s-v1-history/` · Kubernetes Secret · outbox PVC · Psycopg 3 · PostgreSQL | 이력을 켜면 서버 SQLite에 FINAL을 먼저 기록하고 PostgreSQL 커밋 뒤에 대기열에서 지운다. 외부 PostgreSQL의 관리형 선택지는 Amazon RDS for PostgreSQL이다. |
| 호스트와 접근 | Amazon EC2 · AWS Systems Manager · Tailscale · OpenSSH · RunPod Pods | 현재 V1은 EC2 GPU 인스턴스의 K3s에서 동작하고 SSM으로만 접근한다(4.1절). 처음 GPU 시험을 한 RunPod 경로는 4.2절에 표시한다. 별도의 EC2 개발 호스트에는 Tailscale·OpenSSH로 접근한다. 모델 학습은 Kaggle에서 수행했다. |

**구현 범위.** Python `asyncio`와 `websockets`가 현재 서버 진입점이다. 예전 Submission B 그림의 Redis Streams와 독립 추론 워커 Deployment는 AWS 배포에서 구현됐다(4.1절). FastAPI는 쓰지 않는다. 현재 구현 그림에 과거 설계를 함께 보여줄 때는 별도의 ‘향후 목표’ 영역을 사용한다. 협업 과정은 Slack(논의), Atlassian Jira(이슈·스프린트), Git·GitHub(PR·병합), GitHub Actions(CI)로 표시할 수 있다. 이 도구들은 관객 미디어 전송 경로 밖에 둔다.

## 5. 모듈·제품 사전

그림에서는 아래 표의 첫 두 열을 상자와 부제로 사용한다. 세 번째 열은 저장소 루트 기준의 구현 위치다. 경로 앞의 `client/`에는 데스크톱, `server/`에는 양쪽 프로필이 공유하는 추론 엔진, `contracts/`에는 양쪽이 따르는 메시지 규격이 있다.

| 기능 상자 | 제품·라이브러리·형식 | 프로젝트 모듈·엔트리 |
|---|---|---|
| 데스크톱 UI와 세션 시작 | Python, Qt for Python(PySide6), Qt Widgets, Qt Multimedia | `client/encore_client/__main__.py`, `ui/`, `live.py`, `platform_support.py`, `clock.py` |
| 카메라·마이크 입력 | GStreamer 1.x, PyGObject(GI), Linux Video4Linux2의 `v4l2src`, macOS AVFoundation의 `avfvideosrc`, PyObjC, Qt Multimedia `QAudioSource`, NumPy, soxr | `client/encore_client/clips/capture.py`, `sensing/`. GStreamer `tee`로 녹화와 분석 경로 분기 |
| 콘텐츠 플레이어·에코 제거 | GStreamer, WebRTC Audio Processing 계열 `webrtcechoprobe`·`webrtcdsp`, 선형 에코 제거 대체 경로 | `client/encore_client/player/`, `sensing/aec_mode.py`, `sensing/linear_aec.py`. 재생 소리가 마이크에서 관객 반응으로 잡히는 현상을 줄임 |
| 미디어 압축·통신 규약 | Pillow(PIL), WebP/libwebp, JPEG, Opus/libopus, RGB, PCM16, RFC 6455 WebSocket, JSON, JSON Schema Draft 2020-12, Python jsonschema | `client/encore_client/session/session.py`, `session/ws.py`, `contracts/reference/encore_contract.py`, `encore_opus.py`, `contracts/schema/messages.schema.json`. 엔드포인트는 `/v1/sessions/{session_id}/stream`. PC의 WebSocket 구현은 Python 표준 라이브러리 `socket`·`ssl`을 사용 |
| 세션·오디오 분석·판정 | Python asyncio, Python websockets, Python 워커 프로세스, EM-11 반응 규칙 | `server/encore_server/`의 `server.py`, `stream.py`, `session.py`, `audio.py`, `profiles.py`, `models.py`, `vision.py`, `worker.py`, `ast_worker.py`, `face_worker.py`, `fusion.py`, `detector.py`. 네 모델의 개별 제품명은 3절 참조 |
| V2 온디바이스 추론 | Python, 프로세스 내부 큐, CPU | `client/encore_client/session/device.py`, `server/encore_server/session.py`. 데스크톱 세션이 큐를 통해 공유 추론 엔진을 호출 |
| 롤링 버퍼·기본 클립 | GStreamer `vp8enc`, `splitmuxsink`, `webmmux`, `opusenc` · VP8 영상, Opus 오디오, WebM 컨테이너 | `client/encore_client/clips/recorder.py`, `capture.py`, `export.py`. 카메라가 허용된 구간의 영상과 활성 마이크 음성을 결합 |
| 저장 목록·화면·사용자 내보내기 | JSON 클립 목록, 선택적 화면 녹화용 GStreamer `ximagesrc`(Linux X11), FFmpeg·ffprobe, MP4/H.264/AAC | `client/encore_client/clips/`의 `model.py`, `storage.py`, `highlights.py`, `deletion.py`, `screen.py`, `screen_map.py`, `download.py`. 기본 자동 저장은 GStreamer WebM이고, 사용자가 MP4로 내려받을 때 FFmpeg를 사용 |
| PC 세션 로그 | SQLite, Python `sqlite3`, 선택적 JSON Lines 상세 로그 | `client/encore_client/session/journal.py`. `sessions.sqlite3`의 `session_log`는 세션·제어와 수락된 리비전을 기록한다. 이벤트 중복 방지 키는 `session_id + event_id + revision`. WebM 파일과 JSON 클립 목록은 별도 저장 |
| 서버 이벤트 이력 | 서버 로컬 SQLite outbox, Psycopg 3, PostgreSQL JSONB, AWS 배포에서는 Amazon RDS for PostgreSQL | `server/encore_server/history.py`, `server/sql/001_reaction_events.sql`. `reaction_events`는 `session_id + event_id`당 FINAL 한 건을 보관하고 원본 영상·음성은 보관하지 않음 |
| 학습·패키징·검증 | Kaggle Notebooks, Jupyter Notebook, SHA-256, pytest, GitHub Actions | `server/tools/kaggle/`, `server/tools/model_folder.py`, `client/tools/compare_webp_upload.py`, `deploy/smoke.py`, `.github/workflows/client.yml`, `.github/workflows/deployment-smoke.yml` |

## 6. 그림에 숫자를 넣을 때

**전송량.** 같은 12초 고정 얼굴·웃음 입력에서 V1 분석 업로드는 RGB+PCM **4,537,091 B**, JPEG Q85+PCM **540,587 B**, WebP Q87+Opus **96,984 B**였다. WebP Q87+Opus는 JPEG+PCM 대비 **82.1% 감소**했다. 같은 입력의 Q80은 76,296 B로 Q87보다 21.3% 작았고, 움직이는 시험 패턴에서는 124,976 B에서 112,586 B로 9.9% 줄었다. 측정 범위는 실제 WebSocket 바이너리 미디어 메시지 본문이며 네트워크 헤더·재전송은 제외했다. 압축 품질별 실제 표정 인식률은 미측정이다.

**모델.** 팀의 FSD50K 오디오 단독 평가에서 실제 웃음 양성 236개 중 기존 YAMNet은 104개, V1은 170개, V2는 135개를 검출했다. 표기는 ‘웃음 양성 검출 수’로 한다. 정확도나 완성된 클립 수와는 측정 단위가 다르다.

**저장과 배포.** 실제 PostgreSQL 18.6과 연결한 시험에서 한 이벤트의 PC SQLite 기록은 OPEN·UPDATE·FINAL 세 행, PostgreSQL 기록은 FINAL 한 행이었다. 양쪽 최종 JSON이 일치했다. Compose 4개 조합과 Kubernetes 4개 조합의 설정 렌더링을 검증했다. RunPod에서 수행한 확인 범위는 4.2절에 기록했다. AWS 배포는 롤아웃마다 V1 이미지를 빌드해 K3s에 올리고, 웃음 FINAL이 RDS에 저장됐는지 확인한다(4.1절).

## 7. 다른 편집자에게 넘길 때

1. 기존 세 장의 제목은 ‘V1 원격 추론’, ‘V2 온디바이스 추론’, ‘V1 배포’로 유지한다. 배포 페이지에는 현재 AWS 구성(4.1절)을 중심에 두고, 이전 RunPod 실증 경로(4.2절)와 Compose·Kubernetes 구성(4.3절)을 구분해 배치한다. 상자에는 **제품명과 역할**을 함께 쓴다. 예를 들어 ‘SQLite’는 위치에 따라 ‘PC 세션 로그’ 또는 ‘서버 FINAL 전송 대기열’이 된다.
2. V1·V2 상단에는 3절의 해당 학습 경로 두 줄을 배치한다. 런타임 흐름은 실선, 학습된 파일의 전달은 ‘모델 파일’이라고 표시한 점선으로 연결한다. V1·V2의 공통 PC 기능은 같은 이름과 색을 유지한다.
3. 원격 경계를 넘는 두 화살표를 따로 그린다. PC에서 V1 서버로 향하는 화살표는 ‘분석 미디어 · WebP + Opus’, 돌아오는 화살표는 ‘이벤트 메타데이터 · 촬영 시각’이다. V2에서는 분석 입력을 앱 내부 큐로 보내고 반응 이벤트를 같은 앱의 세션으로 돌려준다. 원본 촬영 → 버퍼 → WebM은 두 장 모두 PC 안에서 끝난다.
4. 배포 그림에는 확인한 수준을 붙인다. 팀 main, AWS 배포, 이전 RunPod 실증, 로컬 CPU 재생 시험 범위를 구별한다. AWS 배포에서 RDS 이력 저장은 켜져 있다.

**원본과 근거**
[팀 main 기준 커밋](https://github.com/SWE-encore/encoremoment/commit/f9e24caf13faefef8f55b807952f96f405ad3b3b) · [모델 프로필과 평가](https://github.com/SWE-encore/encoremoment/blob/f9e24caf13faefef8f55b807952f96f405ad3b3b/docs/app-versions.md) · [V1 코덱 협상 PR](https://github.com/SWE-encore/encoremoment/pull/86)
[기존 구조도 설명](../architecture.md) · [12월 1일 draw.io 3페이지 · 수정용 원본](encore-moment.drawio) · [벤치마크 원본과 측정 조건](../em-11-model-comparison.md)
