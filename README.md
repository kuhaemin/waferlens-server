# WaferLens 서버

웨이퍼 맵 이미지를 받아 AI 모델로 결함 여부와 유형을 판정하고, 확신이 낮은 판정은 사람이 최종 판정하도록 분리하는 Flask 서버입니다. 확정된 판정만 이력으로 쌓아 기간별 수율과 반복 결함을 집계합니다.

- 공모전: 2026 지역혁신 인재양성 연합 페스티발 AI/DX 산출물 분야 대상
- 팀: 3인 (서버, DB, 판정 기준 설계: 구해민 / AI 모델 학습: 팀원 / 안드로이드 화면: 팀원)
- 이 저장소의 `app.py`는 구해민이 작성했습니다. 서버 코드 초안 작성과 오류 수정에 생성형 AI(Gemini)를 활용했고, 기능 정의와 실행 검증, 수정은 직접 했습니다.

## 구조

```
Android 앱  ⇄  REST API (JSON)  ⇄  Flask 서버 (app.py)  ⇄  SQLite (wafer_history.db)
                                        │
                                        └─ Keras 모델 (Stage 1 양품/불량 → Stage 2 결함 유형)
```

## 판정 규칙

| 조건 | 판정 | review_status |
| --- | --- | --- |
| Stage 1이 정상으로 판단 | 양품 (Normal) | normal |
| Stage 1이 불량으로 판단, 불량 확률 0.70 미만 | 검토 대기 (ReviewPending) | pending |
| Stage 1이 불량으로 판단, 불량 확률 0.70 이상 | 불량 (Defect) | confirmed |

검토 대기 건은 사람이 최종 판정하면 `confirmed`로 바뀌고 그때부터 이력에 나타납니다.

## API

| API | 메서드 | 역할 |
| --- | --- | --- |
| `/ping` | GET | 서버 연결 확인 |
| `/predict/wafer` | POST | 이미지(`file`, multipart)를 받아 판정 후 DB 저장 |
| `/api/review` | GET | 검토 대기 목록 조회 |
| `/api/review/<id>` | POST | 사람의 최종 판정 반영 (`{"status": "Normal" 또는 "Defect", "defect_type": "..."}`) |
| `/api/history` | GET | 확정된 이력 조회 (`?filter=normal`, `center`, `edge`, `scratch`, `etc`) |
| `/api/history` | DELETE | 이력 전체 삭제 |
| `/api/stats` | GET | 수율, 결함 유형 순위, 검토 대기 수, 24시간 반복 결함 경고 (`?start_date=YYYY-MM-DD&end_date=YYYY-MM-DD`) |

## DB: inspection_history

| 컬럼 | 의미 |
| --- | --- |
| id | 검사 번호 |
| is_defective | 정상 0, 결함 1 |
| defect_type | center, edge, scratch, etc, none |
| review_status | normal, pending, confirmed |
| image_path | 검토용 원본 이미지 경로 |
| defect_probability | Stage 1 불량 확률 |
| created_at | 검사 시각 (한국 시간) |

서버를 시작하면 테이블이 없을 때 새로 만들고, 기존 DB에 빠진 컬럼이 있으면 데이터를 지우지 않고 추가합니다.

## 실행 방법

```bash
pip install -r requirements.txt
python app.py      # http://0.0.0.0:5001
```

학습된 모델 파일(`wafer_model_stage1_stage2_best.keras`)은 용량 문제로 저장소에 포함하지 않았습니다. `app.py`와 같은 폴더에 두어야 판정 API가 동작합니다.

## 한계

- 검토 대기 건도 불량으로 집계되어 검토 전에는 수율이 낮게 계산됩니다.
- 정상으로 잘못 판정된 결함은 검토 단계로 넘어가지 않습니다.
- 로컬 서버와 단일 SQLite 파일 기준으로, 인증과 동시 요청, 배포 환경은 검증하지 않았습니다.
- 개발 편의를 위해 Flask 내장 서버를 `debug=True`로 실행합니다. 실제 배포 시에는 디버그 모드를 끄고 Gunicorn 같은 운영용 서버로 실행해야 합니다.
