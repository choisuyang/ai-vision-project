# ai-vision-project

Jetson Orin Nano와 RealSense D435로 **물체의 3D 위치·잡는 방향과 사람 손의 잡기 과정(닿음 → 잡기 → 들기 → 놓기)을 실시간으로 읽고**, 원본 깊이와 함께 기록하는 엣지 비전 시스템입니다.

마지막 시연 20판을 블라인드 정답으로 채점한 결과는 **목표 미달**입니다(판 맞음 16/20, 기준 18). 이 저장소는 맞은 것과 못 맞은 것을 숫자 그대로 적습니다.

> 이 저장소에는 **코드, 학습한 물체 검출 모델, 글자로 된 결과 자료**가 있습니다. 녹화, 학습 이미지·라벨, TensorRT 엔진, 그림·영상은 넣지 않았습니다. 그래서 내려받은 것만으로는 아래 숫자를 다시 낼 수 없습니다. 무엇이 더 필요한지는 [포함하지 않은 것](#포함하지-않은-것)에 적었습니다.

## 장비

| 항목 | 내용 |
|---|---|
| 보드 | Jetson Orin Nano 8GB (NVMe, JetPack 6.2, Python 3.10) |
| 카메라 | Intel RealSense D435, 컬러·깊이 640×480 30fps (USB 3.2) |
| 연결 | PC와 USB 링크(`192.168.55.1`). 확인 화면은 이 주소에만 열립니다 |
| 물체 | 텀블러, 상자, 마우스 3종 |
| PC | 학습·분석·MuJoCo 재생용 (Python 3.12) |

## 구성

| 단계 | 하는 일 | 파일 |
|---|---|---|
| F0 작업대 평면 | 빈 작업대 깊이에서 평면을 맞춤 (RANSAC → SVD). 높이 계산의 기준 | `f023.py` |
| 물체 검출 (B1) | YOLO11n을 실제 책상 사진 518장으로 학습 → TensorRT FP16 엔진 | `train_ladderB.py`, `ladderC/export_engines.py` |
| 3D 위치 | 깊이를 컬러에 정렬 → 박스 영역 깊이 중앙값 → 카메라 좌표 → 시간 평활(EMA) | `pos3d.py` |
| 잡는 방향 | 작업대 평면 위 물체 윗면의 긴 변 방향(상자), 주축 방향(그 밖) | `f023.py` |
| 손 추적 | MediaPipe 손 추적을 별도 프로세스에서 격프레임으로 | `f45.py` |
| F5 잡기 상태 (E2) | 손-물체 3D 거리와 물체 높이로 없음 → 접근 → 접촉 → 잡기 → 들기 → 내려놓음 → 놓기 | `f45.py` |
| 기록 | 원본 깊이·컬러 30fps 무압축 녹화(.db3) + 상태 전이 기록 + 측정 조건 헤더 | `rawrec.py`, `record_bag.py` |
| 확인 화면 | 브라우저 한 화면에서 영상·수치·녹화·촬영 안내 | `dashboard.py` |

### F5 잡기 조건과 감싸 쥐기

접촉에서 잡기로 넘어가는 조건은 둘 중 하나입니다.

1. **엄지-검지**: 엄지와 검지 사이 거리가 0.2초 동안 멈춰 있고(±8 mm), 그 값이 물체 폭의 0.5~1.2배.
2. **감싸 쥠** (2026-12-12 추가): 손끝 4개 이상이 "보임 + 물체 박스 안 + 닿음 범위"인 채 0.5초.

2번을 넣은 까닭은 텀블러를 감싸 쥐면 엄지가 가려져 엄지-검지 거리가 튀고, 그래서 잡기로 넘어가지 않았기 때문입니다. 들기는 물체 높이가 +3 cm 오른 것으로 보고, 물체 높이를 0.3초 넘게 못 재면 손목 높이로 대신합니다.

## 모델

| 파일 | 크기 | 내용 |
|---|---|---|
| `vision/ladderC/weights/B1_s0_last.pt` | 5.5 MB | 쓰는 모델(B1 seed 0)의 PyTorch 가중치. sha1 `7e77b57414` |
| `vision/ladderC/fp16/B1_s0_last.onnx` | 10.6 MB | 같은 가중치를 엔진으로 바꿀 때 나온 ONNX (640×640, 배치 1). sha1 `ecbf0c08c5` |

- **찾는 것**: `tumbler`(텀블러), `box`(상자), `mouse`(마우스) 3종. 한 책상에서 찍은 이 물체들로만 학습해서 다른 물체나 다른 텀블러·상자·마우스에는 맞지 않을 수 있습니다.
- **학습 출발점**: YOLO11n. Ultralytics가 공개한 기본 가중치 `yolo11n.pt`에서 시작했고, 그 파일은 여기에 넣지 않았습니다(Ultralytics 배포처에서 받습니다).
- **학습 데이터**: 실제 책상 사진 518장(검증 90장). 사람 손이 나와서 **포함하지 않았습니다**.
- **TensorRT 엔진(.engine)은 넣지 않았습니다.** 엔진은 만든 장비와 TensorRT 버전에 묶여서 다른 곳에서는 쓸 수 없습니다. Jetson에서 직접 만듭니다.

```bash
cd vision/ladderC
mv fp16 fp16_onnx        # export_engines.py는 fp16/ 폴더가 이미 있으면 멈춥니다
YOLO_AUTOINSTALL=false python3 export_engines.py fp16
```

`export_engines.py`는 `weights/B1_s0_last.pt`에서 ONNX를 거쳐 `fp16/B1_s0_last.engine`을 만듭니다(Ultralytics export, `half=True`, `simplify=False`). 측정에 쓴 Jetson에서는 약 7분(441초) 걸렸습니다. 들어 있는 ONNX는 이때 생긴 중간 파일입니다. ONNX에서 바로 엔진을 만드는 것(`trtexec` 등)은 이 프로젝트에서 해 보지 않았습니다.

모델 파일 안에는 Ultralytics가 적어 둔 라이선스 표시(AGPL-3.0)와 학습 때의 자료 폴더 경로가 들어 있습니다([라이선스](#라이선스)).

## 결과 자료

`data/results_20261212.zip` (4.1 MB, 풀면 약 17 MB, 파일 1,052개). **글자 자료만** 있습니다(csv, json, jsonl, md, txt). 그림·영상·녹화·학습 사진·라벨은 없습니다.

| zip 안 폴더 | 내용 | 출처 |
|---|---|---|
| `dev_data/` | 단계별 측정 결과표·요약·실행 로그 (날짜와 주제별 23개 폴더) | 개발 노트에 붙였던 자료 |
| `recordings_text/` | 녹화마다 같이 저장된 글자 기록 81판(38개 폴더). `<이름>.json`은 측정 조건 헤더(설정, 코드 해시, 상태 전이), `<이름>_f6.jsonl`은 프레임마다 한 줄(물체 위치, 손목·엄지 끝·검지 끝 3점의 카메라 mm 좌표와 손끝 상태, 잡기 상태) | 시연 20판(다시 찍은 판 포함), 물체 위치 정답 측정, 12-12 물리 확인과 감싸 쥐기 실물 11판 |
| `posgt_20261211/` | 물체 위치 정답 측정의 기록 양식, 분석 결과, 요약 | `posgt_analyze.py` 출력 |
| `f45grip_20261212/` | 감싸 쥐기 수정 전후 비교: 녹화 목록, 비교표, 시연 20판 정답표, 실행별 요약과 판별 결과 | `grip_run.py`, `grip_compare.py` 출력 |

- 카메라 일련번호는 `000000000000`으로, 컴퓨터 사용자 이름과 호스트 이름은 `user`, `jetson`으로 바꿨습니다. 그 밖의 값은 원본 그대로입니다.
- 버린 측정과 나빠진 결과도 들어 있습니다. 숫자의 뜻과 조건은 아래 [주요 결과](#주요-결과)와 [한계](#한계)를 먼저 보세요.
- 녹화 원본이 없어서 이 자료만으로 영상을 다시 돌릴 수는 없습니다. 표와 요약을 다시 계산하는 데 쓸 수 있습니다.

## 폴더

스크립트는 `vision/`에 있고, 엔진을 만들고 재는 것 몇 개와 모델은 `vision/ladderC/`에 있습니다. Jetson의 `~/vision`과 같은 배치이고, 스크립트끼리 같은 폴더에서 서로 불러 쓰기 때문에 더 나누지 않았습니다.

| 묶음 | 파일 |
|---|---|
| 실시간 (Jetson) | `dashboard.py`, `f45.py`, `f023.py`, `pos3d.py`, `rawrec.py`, `record_bag.py`, `snap_now.py`, `start_dashboard.sh`, `stop_dashboard.sh` |
| 녹화 재생·평가 | `eval_f45.py`, `score_demo20.py`, `measure_f23.py`, `grip_run.py`, `grip_compare.py`, `f5_holds.py`, `grasp_pair.py`, `grasp_eval.py`, `pos10_tumbler.py`, `move_a5_eval.py`, `move_a5_plot.py`, `mark_angle.py`, `shoot_d.py` |
| 학습 데이터·학습 | `extract_frames.py`, `auto_label.py`, `make_review.py`, `make_confirmed.py`, `make_subset.py`, `augment_frames.py`, `train_ladderB.py`, `eval_ladderB.py` |
| 엔진·속도 | `ladderC/` 안: `export_engines.py`, `run_export.sh`, `eval_ladderC.py`, `live_fps.py`, `rec_fps_test.py`, `run_measure.sh`, `dump_align.py` / `vision/` 안: `bench_engine.py`, `hand_speed.py`, `live_fps30.py`, `run_live30.sh`, `rec_fps_test30.py`, `rec_comp_test.py`, `bag_gaps.py` |
| 녹화 파일 읽기 | `read_db3_pc.py`, `rs_play_align_pc.py`, `dump_frames.py` |
| 로봇팔 관점·MuJoCo (PC) | `pregrasp_mvp1.py`, `pregrasp_targets.py`, `pregrasp_mujoco.py` |
| 물체 위치 정답 측정 (PC) | `posgt_paper.py`, `posgt_analyze.py`, `posgt_tumbler_height.py` |
| 시험 | `test_f45.py`, `test_f45_wrap.py`, `test_score_demo20.py`, `test_posgt.py`, `test_pregrasp_mvp1.py`, `test_pregrasp_mujoco.py`, `test_dashboard_default.py`, `test_dashboard_f5auto.py`, `test_dashboard_guide.py`, `test_augment_frames.py`, `test_auto_label.py` |
| 예시 설정 | `plane.example.json` (작업대 평면 파일의 모양. 카메라 일련번호는 0으로 바꿈) |

## 실행법

필요한 패키지는 `requirements.txt`에 참고용으로 적었습니다. Jetson의 torch·TensorRT와 pyrealsense2는 따로 설치해야 합니다.

### 실시간 화면 (Jetson)

```bash
cd vision
./start_dashboard.sh                      # 기본 모델: ladderC/fp16/B1_s0_last.engine
./start_dashboard.sh --model ladderC/weights/B1_s0_last.pt   # 엔진 없이 가중치로
./stop_dashboard.sh
```

- PC 브라우저에서 `http://192.168.55.1:8080`을 엽니다. USB 링크 주소에만 열리고, 그 주소가 없으면 시작하지 않습니다.
- 기본 모델인 엔진(`ladderC/fp16/B1_s0_last.engine`)은 저장소에 없습니다. 위 [모델](#모델) 절대로 먼저 만들거나, `--model ladderC/weights/B1_s0_last.pt`로 PyTorch 가중치를 그대로 씁니다(더 느림).
- 작업대 평면(`plane.json`)은 화면에서 빈 작업대로 한 번 잡습니다.

### 녹화 재생·평가 (Jetson)

```bash
python3 eval_f45.py --spec bags/<폴더>/<녹화>.db3:box      # 녹화 한 판에 F4·F5를 다시 돌림
python3 grip_run.py --lib . --list list.txt --out out_dir   # 여러 녹화를 한 번에 (전후 비교용)
python3 grip_compare.py out_before out_after                # 두 결과 폴더 비교
```

### 시험 (녹화 없이 돕니다)

```bash
python3 test_f45_wrap.py .          # 감싸 쥐기 규칙 21항목
python3 test_f45.py                 # F5 단위 시험 (실물 녹화 시험은 자료가 없으면 건너뜀)
python -X utf8 test_posgt.py
python -X utf8 test_pregrasp_mvp1.py
python -X utf8 test_pregrasp_mujoco.py   # mujoco 필요
```

### 경로에 대해

몇몇 PC용 스크립트는 기본값이 작성자 PC의 자료 폴더(`D:\AI 비전 프로젝트\...`)를 가리킵니다. 인자(`--bags`, `--gt` 등)나 환경 변수(`POSGT_LIB`, `POSGT_BAGS`, `F45_DIR`, `F45_EYE_CSV`)로 바꿔 쓰거나 파일 위쪽의 경로를 고쳐야 합니다.

## 주요 결과

일하는 방식은 하나였습니다. **기본형부터 시작해 한 번에 하나만 바꾸고, 같은 녹화로 다시 재고, 나빠진 결과도 적는다.**

### 단계별로 잰 것

| 단계 | 결과 | 조건 |
|---|---|---|
| 3D 위치 | 두 물체 사이 거리 45쌍의 오차: 정렬 없음 331 mm → 정렬 **8.0 mm** | 640×480 15fps, 카메라에서 약 41~69 cm. 정답이 줄자(쌍마다 약 ±7 mm)라 8 mm는 줄자 한계와 같은 크기 |
| 흔들림 | Z 표준편차 약 1.3 mm → 0.3 mm (정렬만 → EMA까지) | 같은 조건 |
| 물체 검출 | mAP50 0.971, mAP50-95 0.733, 손에 가린 30장 중 놓침 3장 | 실제 사진 518장 학습, 검증 90장 (mAP는 conf 0.001, 놓침은 conf 0.4·IoU 0.5) |
| 엔진 | 추론 약 23.1 → 10.6 ms (PyTorch → TensorRT FP16), mAP50-95 −0.003 | 640×640, MAXN_SUPER, 저장 이미지 300장 |
| 잡는 방향 | 상자 9판: 주축 방식 7.67° → 윗면 사각형 방식 **1.11°** | 정답 표시 흔들림(최대 2.21°)과 같은 크기 |
| 녹화 | 무압축 30fps, 35초 녹화 9회에서 컬러·깊이 빠짐 0 | 압축을 켜면 약 20% 빠졌음 |

**좋아지지 않아 기각한 것**: 증강·합성 학습 데이터(실제 518장 판보다 낫다고 말할 수 없었음), INT8 엔진(2.4 ms를 얻고 mAP50 0.020을 잃음), 깊이 후처리 필터(CPU 13 ms를 써서 뺌).

### 시연 20판 (2026-12-09)

드는 판 14 + 안 드는 판 6. 기준과 채점 스크립트를 촬영 전에 잠갔고, 정답은 표시자 둘이 녹화를 무작위 번호로 받아 따로 찍었습니다. 표시자는 사람이 아니라 **AI 에이전트 둘**입니다.

| 기준 | 목표 | 결과 | 판정 |
|---|---|---|---|
| 판 맞음 (표시자 1, 2 모두) | 18/20 이상 | **16/20** | 미달 |
| 안 드는 판의 잘못 들기 | 1 이하 | **0/6** | 통과 |
| 전이 시각 차이 중앙값 (45개) | 0.3초 이하 | **0.38초** (p95 2.03초) | 미달 |
| 전체 FPS (녹화 중 평균) | 15 이상 | **21.8** (판별 최저 15.4) | 통과 |
| 지연 중앙값 | 100 ms 이하 | **92.6 ms** | 통과 |
| 지연 p95 | 100 ms 이하 | **121.0 ms** | 미달 |

조건: USB 3.2, 640×480 30fps 무압축 녹화와 동시 처리, MAXN_SUPER, 판마다 15초. FPS·지연은 녹화와 동시에 돈 값입니다.

### 시연 뒤 (12-10 ~ 12-12)

- **로봇팔 관점**: 사람 손 자세를 2지 그리퍼에 그대로 옮기면 MuJoCo에서 15판 중 **들림 0판**이었습니다. 물체 모형으로 자세를 정하는 규칙은 15/15이지만 물체를 모형 자리에 둔 양성 대조이고, 자료 안의 실제 중심 차이를 넣으면 **9/15**입니다.
- **카메라를 어디까지 믿나**: 닿는 순간의 손끝–물체 겉면 거리는 중앙값 5.5 mm, p95 15.8 mm였습니다. 카메라로 믿는 도착 문턱은 20 mm이고, "카메라로 1 cm까지"는 확인되지 않았습니다.
- **물체 위치 정답 측정**: 기준점을 인쇄한 A4 종이를 정답으로 놓고 mm로 쟀습니다. 텀블러 중앙값 5.3 mm(최대 8.2), 세운 상자 4.6 mm(최대 6.8), 마우스 16.8 mm(최대 20.9). **깊이가 거리를 3~5.5% 멀게 읽는다**는 것을 자·A4 종이·물체 높이 세 가지로 확인했습니다.
- **감싸 쥐기 수정**: 기존 녹화 63개 중 53개는 전이가 완전히 같고, 들기 50 → 50, 정답에 잡기·들기가 없는 판의 잘못 잡기·들기 0 → 0입니다. 실물 11판에서 감싸 쥐기 5판은 모두 잡기에 들어갔습니다(프레임을 버리지 않는 재생은 옛 판도 5/5). 프레임이 빠지는 실시간 속도 재생에서는 감싸 쥐기 5판의 잡기가 **옛 판 6/20 → 새 판 20/20**입니다(판본마다 4번씩).

## 한계

- 물체 3종, 한 책상, 한 사람의 손, 하루 20판입니다. 다른 물체·조명·사람으로 넓혀 말할 수 없습니다.
- 정답 표시자가 AI 에이전트 둘입니다. 사람 눈으로 다시 표시하면 달라질 수 있습니다. 들기·내려놓음 정답을 같은 D435 깊이로 정해서, 깊이 자체의 오차는 정답과 시스템에 같이 들어갑니다.
- 틀린 4판은 놓기 없음 2판, 잡기·놓기 없음 1판, 들기 없음 1판입니다. 놓기 규칙에 빈틈이 있고(잡기 → 접촉 → 접근 길에 놓기가 없음, 손을 물체에 얹고 있으면 내려놓음에 머묾), 내려놓음·놓기를 정답보다 늦게 찍습니다(+0.35초, +0.67초). 까닭은 확인하지 못했습니다.
- 손끝만 0.5초 얹어도 잡기가 됩니다(실물 손끝 얹기 2/2 잡기, 들기 0). 닿기와 잡기를 가르는 능력은 시연에서 시험되지 않았습니다.
- 접근·접촉 없이 바로 잡기가 서면 들기용 손목 기준이 쥔 때 높이로 잡혀, 물체 높이를 못 재는 장면에서 거짓 들기가 날 수 있는 길이 남아 있습니다.
- 손 추적이 한 손만 따라갑니다.
- 손과 텀블러가 함께 있으면 녹화 중 약 12~16 fps로, 실시간 30fps에 못 미치고 시연 기준 15 FPS에도 못 미친 판이 있습니다.
- 로봇팔 관점의 결과는 실물 로봇 없이 사람 손 녹화와 MuJoCo로 낸 것입니다. 팔이 없고 그리퍼 치수·힘·마찰은 가정입니다.
- 깊이가 거리를 3~5.5% 멀게 읽는 것은 보정하지 않았습니다.

## 포함하지 않은 것

| 뺀 것 | 까닭 | 다시 만들려면 |
|---|---|---|
| 녹화(.db3)와 판별 기록 | 사람 손·몸이 나옴 | `record_bag.py`나 확인 화면으로 직접 녹화 |
| 학습 이미지·라벨 | 사람 손이 나옴 | `extract_frames.py` → `auto_label.py` → `make_review.py` → `make_confirmed.py` |
| TensorRT 엔진 (.engine) | 만든 장비와 TensorRT 버전에 묶임 | `ladderC/export_engines.py` ([모델](#모델) 절) |
| 기본 가중치 `yolo11n.pt` | Ultralytics가 공개한 파일 | Ultralytics 배포처 |
| MediaPipe 패키지 사본(`.mp_legacy/`)과 손 모델 | 남의 패키지 사본, 58 MB | `pip install --target vision/.mp_legacy mediapipe==0.10.18` (`f45.py`가 이 폴더의 `mediapipe.solutions`를 씀) |
| 그림·영상 | 사람이 나오는 것은 넣지 않음. 이 저장소에는 그림이 없음 | — |
| 프레임별 재생 기록 일부 | 감싸 쥐기 전후 비교의 프레임별 기록(약 70 MB)은 커서 뺌. 요약과 판별 결과만 zip에 있음 | `grip_run.py`로 다시 만듦 (녹화 필요) |
| `plane.json`, `dashboard_state.json`, 로그 | 현장 설정 | 확인 화면에서 다시 잡음. 모양은 `plane.example.json` |

## 라이선스

라이선스 없음. 이 저장소에는 LICENSE 파일이 없습니다.

모델 파일(`B1_s0_last.pt`, `B1_s0_last.onnx`) 안에는 Ultralytics가 넣은 AGPL-3.0 표시가 있습니다.

모델 파일(vision/ladderC/weights/B1_s0_last.pt, vision/ladderC/fp16/B1_s0_last.onnx)은 Ultralytics의 AGPL-3.0 가중치(yolo11n.pt)에서 이어 학습한 것으로, Ultralytics AGPL-3.0 조건을 따릅니다.
