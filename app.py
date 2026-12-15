import io
import os
import sqlite3
from datetime import datetime, timedelta

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from tensorflow.keras.models import load_model


app = Flask(__name__)


# ==========================================
# 1. 경로 설정
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "wafer_model_stage1_stage2_best.keras"
)

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "static",
    "uploads"
)

DB_PATH = os.path.join(
    BASE_DIR,
    "wafer_history.db"
)

os.makedirs(UPLOAD_DIR, exist_ok=True)

# Stage 1 클래스 순서
# 0: Normal, 1: Defective
STAGE1_CLASSES = ["Normal", "Defective"]

# Stage 2 클래스 순서
# 0: Center, 1: Edge, 2: Scratch, 3: Etc
DEFECT_MAP = {
    0: "center",
    1: "edge",
    2: "scratch",
    3: "etc"
}

IMAGE_SIZE = (128, 128)


# ==========================================
# 2. 시간 설정
# ==========================================

def get_kst_time():
    return (
        datetime.utcnow() + timedelta(hours=9)
    ).strftime("%Y-%m-%d %H:%M:%S")


# ==========================================
# 3. AI 모델 불러오기
# ==========================================

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}"
        )

    model = load_model(MODEL_PATH)

    print("=" * 50)
    print("AI 모델 로드 성공")
    print("모델 경로:", MODEL_PATH)
    print("모델 출력 이름:", model.output_names)
    print("모델 입력 형태:", model.input_shape)
    print("모델 출력 형태:", model.output_shape)
    print("=" * 50)

    # 현재 최종 모델의 출력 이름 확인
    required_outputs = {
        "stage1_output",
        "stage2_output"
    }

    actual_outputs = set(model.output_names)

    if not required_outputs.issubset(actual_outputs):
        raise ValueError(
            "현재 모델의 출력 이름이 예상과 다릅니다. "
            f"예상: {required_outputs}, "
            f"실제: {actual_outputs}"
        )

except Exception as e:
    print("AI 모델 로드 실패:", e)
    model = None


# ==========================================
# 4. 데이터베이스 초기화
# ==========================================

def init_db():
    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS inspection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                is_defective INTEGER,
                defect_type TEXT,
                review_status TEXT DEFAULT 'confirmed',
                image_path TEXT,
                defect_probability REAL,
                created_at TEXT
            )
        """)

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(inspection_history)"
            )
        }

        if "review_status" not in columns:
            conn.execute("""
                ALTER TABLE inspection_history
                ADD COLUMN review_status TEXT DEFAULT 'confirmed'
            """)

        if "image_path" not in columns:
            conn.execute("""
                ALTER TABLE inspection_history
                ADD COLUMN image_path TEXT
            """)
        if "defect_probability" not in columns:
            conn.execute("""
                ALTER TABLE inspection_history
                ADD COLUMN defect_probability REAL
             """)


init_db()


# ==========================================
# 5. 이미지 전처리
# ==========================================

def preprocess_image(file_bytes):

    with Image.open(io.BytesIO(file_bytes)) as source:

        # 흑백 이미지로 변환
        image = source.convert("L")

        # 학습 코드와 동일하게 128 x 128 크기로 변경
        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.BILINEAR
        )

        # NumPy 배열 변환
        image_array = np.asarray(
            image,
            dtype=np.float32
        )

    # 픽셀값 0~255 -> 0~1
    # 최종 모델 학습 시 사용한 정규화 방식
    image_array = image_array / 255.0

    # (128, 128) -> (128, 128, 1)
    image_array = np.expand_dims(
        image_array,
        axis=-1
    )

    # (128, 128, 1) -> (1, 128, 128, 1)
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # 입력 형태 확인
    if image_array.shape != (1, 128, 128, 1):
        raise ValueError(
            f"잘못된 이미지 형태: {image_array.shape}"
        )

    if not np.all(np.isfinite(image_array)):
        raise ValueError(
            "이미지에 유효하지 않은 값이 포함되어 있습니다."
        )

    return image_array


# ==========================================
# 6. 모델 출력값 해석
# ==========================================

def get_stage_outputs(predictions):

    if model is None:
        raise RuntimeError(
            "AI 모델이 로드되지 않았습니다."
        )

    output_names = list(model.output_names)

    # Keras 예측 결과가 딕셔너리인 경우
    if isinstance(predictions, dict):

        outputs_by_name = predictions

    # Keras 예측 결과가 리스트 또는 튜플인 경우
    elif isinstance(predictions, (list, tuple)):

        if len(predictions) != len(output_names):
            raise ValueError(
                "모델 출력 개수가 일치하지 않습니다. "
                f"결과 개수: {len(predictions)}, "
                f"출력 이름: {output_names}"
            )

        outputs_by_name = dict(
            zip(output_names, predictions)
        )

    else:
        raise ValueError(
            "예상하지 못한 모델 출력 형식: "
            f"{type(predictions).__name__}"
        )

    # 최종 모델의 출력 이름으로 구분
    stage1 = outputs_by_name.get("stage1_output")
    stage2 = outputs_by_name.get("stage2_output")

    if stage1 is None or stage2 is None:
        raise ValueError(
            "Stage 출력값을 찾을 수 없습니다. "
            f"모델 출력 이름: {output_names}, "
            f"예측 결과 키: {list(outputs_by_name.keys())}"
        )

    stage1 = np.asarray(
        stage1,
        dtype=np.float32
    ).reshape(-1)

    stage2 = np.asarray(
        stage2,
        dtype=np.float32
    ).reshape(-1)

    # Stage 1: Normal / Defective
    if stage1.size != 2:
        raise ValueError(
            f"Stage 1 출력 크기 오류: {stage1.size}"
        )

    # Stage 2: Center / Edge / Scratch / Etc
    if stage2.size != 4:
        raise ValueError(
            f"Stage 2 출력 크기 오류: {stage2.size}"
        )

    if not np.all(np.isfinite(stage1)):
        raise ValueError(
            "Stage 1 출력에 NaN 또는 Inf가 있습니다."
        )

    if not np.all(np.isfinite(stage2)):
        raise ValueError(
            "Stage 2 출력에 NaN 또는 Inf가 있습니다."
        )

    return stage1, stage2


# ==========================================
# 7. 서버 연결 확인 API
# ==========================================

@app.route("/ping", methods=["GET"])
def ping():

    return jsonify({
        "message": "Flask server is running"
    })


# ==========================================
# 8. 웨이퍼 이미지 분석 API
# ==========================================

@app.route("/predict/wafer", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({
            "error": "이미지 파일이 전달되지 않았습니다."
        }), 400

    uploaded_file = request.files["file"]
    file_bytes = uploaded_file.read()

    if not file_bytes:
        return jsonify({
            "error": "빈 이미지 파일입니다."
        }), 400

    if model is None:
        return jsonify({
            "error": "AI 모델이 로드되지 않았습니다."
        }), 500

    try:

        # ----------------------------------
        # 1. 이미지 전처리
        # ----------------------------------

        image_array = preprocess_image(file_bytes)

        # ----------------------------------
        # 2. 업로드 원본 이미지 저장
        # ----------------------------------

        saved_filename = (
            "wafer_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            + ".png"
        )

        image_path = os.path.join(
            UPLOAD_DIR,
            saved_filename
        )

        with Image.open(io.BytesIO(file_bytes)) as source:
            source.convert("RGB").save(
                image_path,
                format="PNG"
            )

        # ----------------------------------
        # 3. AI 예측
        # ----------------------------------

        predictions = model.predict(
            image_array,
            verbose=0
        )

        stage1_output, stage2_output = (
            get_stage_outputs(predictions)
        )

        # ----------------------------------
        # 4. Stage 1: Normal / Defective
        # ----------------------------------

        stage1_class = int(
            np.argmax(stage1_output)
        )

        # Stage 1의 Defective 확률
        defect_probability = float(
            stage1_output[1]
        )

        # ----------------------------------
        # 5. Stage 2: 결함 종류 분류
        # ----------------------------------

        stage2_class = int(
            np.argmax(stage2_output)
        )

        predicted_defect_type = DEFECT_MAP[
            stage2_class
        ]

        defect_confidence = float(
            stage2_output[stage2_class]
        )

        # ----------------------------------
        # 6. 디버깅 로그
        # ----------------------------------

        print("=" * 50)
        print("이미지 입력 형태:", image_array.shape)
        print(
            "이미지 픽셀 범위:",
            float(image_array.min()),
            float(image_array.max())
        )
        print("모델 출력 이름:", model.output_names)
        print("Stage 1 확률:", stage1_output)
        print("Stage 2 확률:", stage2_output)
        print("Stage 1 예측 클래스:", STAGE1_CLASSES[stage1_class])
        print("Stage 2 예측 인덱스:", stage2_class)
        print("Stage 2 예측 클래스:", predicted_defect_type)
        print("결함 확률:", defect_probability)
        print("결함 종류 신뢰도:", defect_confidence)
        print("=" * 50)

        # ----------------------------------
        # 7. 최종 판정
        # ----------------------------------

        if stage1_class == 0:

            # 정상 웨이퍼
            result = {
                "status": "Normal",
                "defect_type": "none"
            }

            is_defective = 0
            review_status = "normal"
            saved_defect_type = "none"

        elif defect_probability < 0.70:

            # 결함으로 판단했지만 확률이 기준보다 낮으면
            # 사람이 검토하도록 대기 상태로 저장
            result = {
                "status": "ReviewPending",
                "defect_type": predicted_defect_type
            }

            is_defective = 1
            review_status = "pending"
            saved_defect_type = predicted_defect_type

        else:

            # 결함으로 판단하고 기준 확률도 충족
            result = {
                "status": "Defect",
                "defect_type": predicted_defect_type
            }

            is_defective = 1
            review_status = "confirmed"
            saved_defect_type = predicted_defect_type

        # ----------------------------------
        # 8. 검사 결과 데이터베이스 저장
        # ----------------------------------

        relative_image_path = os.path.relpath(
            image_path,
            BASE_DIR
        ).replace(os.sep, "/")

        with sqlite3.connect(DB_PATH) as conn:

            conn.execute("""
                INSERT INTO inspection_history
                (
                    is_defective,
                    defect_type,
                    review_status,
                    image_path,
                    defect_probability,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                is_defective,
                saved_defect_type,
                review_status,
                relative_image_path,
                defect_probability,
                get_kst_time()
            ))

        # ----------------------------------
        # 9. API 응답
        # ----------------------------------

        result["defect_probability"] = round(
            defect_probability,
            6
        )

        result["defect_confidence"] = round(
            defect_confidence,
            6
        )

        return jsonify(result)

    except Exception as e:

        app.logger.exception(
            "이미지 예측 실패"
        )

        return jsonify({
            "error": "이미지 예측에 실패했습니다.",
            "detail": str(e)
        }), 500


# ==========================================
# 9. 통계 API
# ==========================================

@app.route("/api/stats", methods=["GET"])
def get_stats():

    try:

        start_date = request.args.get("start_date")
        end_date = request.args.get("end_date")

        with sqlite3.connect(DB_PATH) as conn:

            cursor = conn.cursor()

            # 데이터베이스 내 검사 기간
            cursor.execute("""
                SELECT MIN(created_at), MAX(created_at)
                FROM inspection_history
            """)

            min_max_row = cursor.fetchone()

            db_min_date = (
                min_max_row[0].split()[0]
                if min_max_row and min_max_row[0]
                else None
            )

            db_max_date = (
                min_max_row[1].split()[0]
                if min_max_row and min_max_row[1]
                else None
            )

            where_clause = " WHERE 1=1"
            params = []

            if start_date and end_date:

                where_clause += (
                    " AND created_at BETWEEN ? AND ?"
                )

                params.extend([
                    f"{start_date} 00:00:00",
                    f"{end_date} 23:59:59"
                ])

            # 전체 검사 수
            cursor.execute(
                "SELECT COUNT(*) FROM inspection_history"
                + where_clause,
                params
            )

            total_count = cursor.fetchone()[0]

            # 정상 검사 수
            cursor.execute(
                "SELECT COUNT(*) FROM inspection_history"
                + where_clause
                + " AND is_defective = 0",
                params
            )

            normal_count = cursor.fetchone()[0]

            # 결함 검사 수
            cursor.execute(
                "SELECT COUNT(*) FROM inspection_history"
                + where_clause
                + " AND is_defective = 1",
                params
            )

            defect_count = cursor.fetchone()[0]

            # 검토 대기 수
            cursor.execute(
                "SELECT COUNT(*) FROM inspection_history"
                + where_clause
                + " AND review_status = 'pending'",
                params
            )

            review_pending_count = cursor.fetchone()[0]

            # 결함 종류별 개수
            raw_defects = {}

            for defect_type in (
                "edge",
                "scratch",
                "center",
                "etc"
            ):

                cursor.execute(
                    "SELECT COUNT(*) FROM inspection_history"
                    + where_clause
                    + " AND is_defective = 1"
                    + " AND defect_type = ?",
                    params + [defect_type]
                )

                raw_defects[defect_type] = (
                    cursor.fetchone()[0]
                )

            # 최근 24시간 동안 반복된 결함
            cursor.execute("""
                SELECT defect_type, COUNT(*) AS cnt
                FROM inspection_history
                WHERE created_at >=
                    datetime('now', '-1 day', 'localtime')
                  AND is_defective = 1
                  AND defect_type != 'none'
                GROUP BY defect_type
                HAVING cnt >= 3
                ORDER BY cnt DESC
            """)

            repeated_rows = cursor.fetchall()

        # ----------------------------------
        # 수율 계산
        # ----------------------------------

        yield_rate = (
            round(normal_count / total_count * 100, 1)
            if total_count > 0
            else 0.0
        )

        # ----------------------------------
        # 결함 표시 이름
        # ----------------------------------

        display_names = {
            "edge": "Edge",
            "scratch": "Scratch",
            "center": "Center",
            "etc": "Etc"
        }

        # ----------------------------------
        # 결함별 점검 안내
        # ----------------------------------

        reports = {
            "edge": (
                "엣지 비드 제거(EBR) 공정, "
                "테두리 식각 조건 점검 권장"
            ),
            "scratch": (
                "웨이퍼 이송 로봇 핸드(E-Chuck) "
                "스크래치 및 세정 공정 내 이물질 점검 필요"
            ),
            "center": (
                "증착/에칭 박막 두께 불균형 또는 "
                "중심부 가스 분사 노즐 오염 가능성"
            ),
            "etc": (
                "광학 AOI 렌즈 오염 여부 및 "
                "포토레지스트(PR) 도포 상태 점검 필요"
            )
        }

        # 결함 개수 내림차순 정렬
        sorted_defects = sorted(
            raw_defects.items(),
            key=lambda item: item[1],
            reverse=True
        )

        defects_list = []
        cumulative_count = 0

        for defect_type, count in sorted_defects:

            cumulative_count += count

            ratio = (
                round(count / defect_count * 100, 1)
                if defect_count > 0
                else 0.0
            )

            cumulative_ratio = (
                round(
                    cumulative_count / defect_count * 100,
                    1
                )
                if defect_count > 0
                else 0.0
            )

            defects_list.append({
                "type": defect_type,
                "name": display_names[defect_type],
                "count": count,
                "ratio": ratio,
                "cumulative_ratio": cumulative_ratio,
                "report": reports[defect_type]
            })

        # ----------------------------------
        # 반복 결함 경고
        # ----------------------------------

        repeated_names = [
            display_names.get(row[0], row[0])
            for row in repeated_rows
        ]

        repeat_alerts = (
            "최근 24시간 동안 "
            + ", ".join(repeated_names)
            + " 결함 3회 이상 반복 발생"
            if repeated_names
            else ""
        )

        period_text = (
            f"({start_date} ~ {end_date})"
            if start_date and end_date
            else "(전체 기간)"
        )

        return jsonify({
            "total_count": total_count,
            "normal_count": normal_count,
            "defect_count": defect_count,
            "yield_rate": yield_rate,
            "review_pending_count": review_pending_count,
            "repeat_alerts": repeat_alerts,
            "period_text": period_text,
            "defects": defects_list,
            "db_min_date": db_min_date,
            "db_max_date": db_max_date
        })

    except Exception as e:

        app.logger.exception(
            "통계 조회 실패"
        )

        return jsonify({
            "error": str(e)
        }), 500


# ==========================================
# 10. 검사 이력 조회 API
# ==========================================

@app.route("/api/history", methods=["GET"])
def get_history():

    try:

        defect_filter = request.args.get("filter")

        query = """
            SELECT created_at, is_defective, defect_type
            FROM inspection_history
            WHERE review_status != 'pending'
        """

        params = []

        if defect_filter:

            if defect_filter.lower() == "normal":

                query += " AND is_defective = 0"

            else:

                query += " AND defect_type = ?"
                params.append(
                    defect_filter.lower()
                )

        query += " ORDER BY id DESC"

        with sqlite3.connect(DB_PATH) as conn:

            rows = conn.execute(
                query,
                params
            ).fetchall()

        history_list = []

        for created_at, is_defective, defect_type in rows:

            history_list.append({
                "date": created_at,
                "status": (
                    "Normal"
                    if is_defective == 0
                    else "Defect"
                ),
                "defect_type": defect_type
            })

        return jsonify({
            "history": history_list
        })

    except Exception as e:

        app.logger.exception(
            "검사 이력 조회 실패"
        )

        return jsonify({
            "error": str(e)
        }), 500


# ==========================================
# 11. 검사 이력 전체 삭제 API
# ==========================================

@app.route("/api/history", methods=["DELETE"])
def clear_history():

    try:

        with sqlite3.connect(DB_PATH) as conn:

            conn.execute(
                "DELETE FROM inspection_history"
            )

            conn.execute("""
                DELETE FROM sqlite_sequence
                WHERE name = 'inspection_history'
            """)

        return jsonify({
            "message": "모든 검사 기록이 삭제되었습니다."
        })

    except Exception as e:

        app.logger.exception(
            "검사 이력 삭제 실패"
        )

        return jsonify({
            "error": str(e)
        }), 500


# ==========================================
# 12. 검토 대기 목록 조회 API
# ==========================================

@app.route("/api/review", methods=["GET"])
def get_review_list():

    try:

        with sqlite3.connect(DB_PATH) as conn:

            rows = conn.execute("""
                SELECT id, created_at, defect_type, image_path, defect_probability
                FROM inspection_history
                WHERE review_status = 'pending'
                ORDER BY id DESC
            """).fetchall()

        review_list = []

        for record_id, created_at, defect_type, image_path, prob in rows:

            image_url = (
                request.host_url.rstrip("/") + "/" + image_path
                if image_path
                else ""
            )

            review_list.append({
                "id": record_id,
                "created_at": created_at,
                "defect_type": defect_type or "etc",
                "probability": round(prob, 4) if prob is not None else None,
                "reason": (
                    f"불량 확률 {prob * 100:.0f}%로 기준(70%) 미만, 사람이 확인해야 합니다."
                    if prob is not None
                    else "AI 예측 결과를 사람이 확인해야 합니다."
                ),
                "image_url": image_url
            })

        return jsonify({
            "review_list": review_list
        })

    except Exception as e:

        app.logger.exception(
            "검토 대기 목록 조회 실패"
        )

        return jsonify({
            "error": str(e)
        }), 500


# ==========================================
# 13. 검토 결과 반영 API
# ==========================================

@app.route(
    "/api/review/<int:record_id>",
    methods=["POST"]
)
def update_review(record_id):

    try:

        data = request.get_json(silent=True) or {}

        final_status = data.get("status")

        final_defect_type = str(
            data.get("defect_type", "none")
        ).lower()

        if final_status not in ("Normal", "Defect"):

            return jsonify({
                "error": (
                    "status는 Normal 또는 Defect여야 합니다."
                )
            }), 400

        if final_status == "Normal":

            is_defective = 0
            final_defect_type = "none"

        else:

            if final_defect_type not in DEFECT_MAP.values():

                return jsonify({
                    "error": "올바르지 않은 defect_type입니다."
                }), 400

            is_defective = 1

        with sqlite3.connect(DB_PATH) as conn:

            cursor = conn.execute("""
                UPDATE inspection_history
                SET is_defective = ?,
                    defect_type = ?,
                    review_status = 'confirmed'
                WHERE id = ?
            """, (
                is_defective,
                final_defect_type,
                record_id
            ))

            if cursor.rowcount == 0:

                return jsonify({
                    "error": "해당 검사 기록을 찾을 수 없습니다."
                }), 404

        return jsonify({
            "message": "최종 판정이 성공적으로 반영되었습니다."
        })

    except Exception as e:

        app.logger.exception(
            "검토 결과 반영 실패"
        )

        return jsonify({
            "error": str(e)
        }), 500


# ==========================================
# 14. 서버 실행
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=True
    )