# FASTAPI CORE
from fastapi import (
    FastAPI,
    File,
    UploadFile,
    Form,
    Body,
    HTTPException,
    status,
    Depends,
    WebSocket,
    WebSocketDisconnect
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from fastapi.security import OAuth2PasswordRequestForm

# TEMPLATING (if you're using index.html)
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

# STANDARD LIBRARY
import asyncio
import cv2
import time
import threading
import logging
import schedule
import shutil
import uuid
import io
import csv
import os
from typing import Dict, List
from datetime import date, datetime, timedelta

# DATA / IMAGE PROCESSING
import numpy as np
from PIL import Image

# DATABASE
from sqlalchemy.orm import Session

# YOUR PROJECT MODULES
import models
import schemas
import auth
from database import SessionLocal, engine

from Project import FaceRecognitionSystem
from image_utils import ImageJSONConverter
from rfid_scanner import RFIDScanner

# =========================
# LOGGING
# =========================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================
# RETENTION CONFIG
# =========================
RETENTION_CONFIG_FILE = "retention_config.txt"

# --- Failed Recognition Cooldown ---
# Track last failed recognition time to prevent spam
last_failed_recognition_time = {}
FAILED_RECOGNITION_COOLDOWN = 5  # seconds

# --- Current Face Recognition State ---
# Stores the most recently recognized face so RFID verification can check against it
# This ensures the gate only opens when face + RFID match
current_face_recognition = {
    "user_id_no": None,
    "user_full_name": None,
    "timestamp": 0,
    "expire_seconds": 15,  # Face recognition expires after 15 seconds
    "attendance_logged": False  # True after /verify_face_first logs attendance
}

def set_current_face(id_no, full_name):
    """Store the currently recognized face for RFID cross-check"""
    current_face_recognition["user_id_no"] = id_no
    current_face_recognition["user_full_name"] = full_name
    current_face_recognition["timestamp"] = time.time()
    current_face_recognition["attendance_logged"] = False  # reset flag for new scan
    print(f"🧠 Stored current face: {full_name} ({id_no})")

def get_current_face():
    """Get the currently recognized face, or None if expired"""
    if current_face_recognition["user_id_no"] is None:
        return None
    elapsed = time.time() - current_face_recognition["timestamp"]
    if elapsed > current_face_recognition["expire_seconds"]:
        print(f"⏰ Face recognition expired ({elapsed:.1f}s > {current_face_recognition['expire_seconds']}s)")
        clear_current_face()
        return None
    return {
        "id_no": current_face_recognition["user_id_no"],
        "full_name": current_face_recognition["user_full_name"]
    }

def clear_current_face():
    """Clear the stored face recognition"""
    current_face_recognition["user_id_no"] = None
    current_face_recognition["user_full_name"] = None
    current_face_recognition["timestamp"] = 0
    current_face_recognition["attendance_logged"] = False

def mark_attendance_logged():
    """Mark that attendance was already logged for the current face.
    This prevents /verify_face_first and /verify_gate_entry from both logging attendance
    for the same tap when both code paths race to process the same card.
    """
    current_face_recognition["attendance_logged"] = True
    print("📝 Attendance marked as already logged for current face")

def is_attendance_logged():
    """Check if attendance was already logged for the current face"""
    return current_face_recognition.get("attendance_logged", False)


# ── ATTENDANCE SEQUENCING (TIME IN ↔ TIME OUT) ──────────────────────────────
#
# Business rule (per user, per calendar day):
#   1st successful tap → TIME IN
#   2nd successful tap → TIME OUT
#   3rd successful tap → TIME IN
#   4th successful tap → TIME OUT
#   ... and so on.
#
# ONLY successful scans advance the sequence. Failed scans (no face, spoof,
# mismatch, low confidence, system error) live in the separate `FailedScan`
# table and MUST NOT affect the next expected action.
#
# Storage model (updated):
#   Each successful tap produces ONE AttendanceLog row.
#     log_type = 'time_in'  → entry event
#     log_type = 'time_out' → exit event
#   `time_in` holds the wall-clock timestamp for every row (its column name is
#   kept for backward compatibility). The legacy `time_out` column is no
#   longer written for new rows.
#
#   So "entry logs" and "exit logs" are both first-class history records and
#   render on the dashboard as separate items.
#
# Decision rule:
#   successful_taps_today % 2 == 0  →  next successful tap is TIME IN
#   successful_taps_today % 2 == 1  →  next successful tap is TIME OUT
# ─────────────────────────────────────────────────────────────────────────────
def count_successful_taps_today(db: Session, user_id: int, today=None) -> int:
    """
    Return how many successful attendance tap events the user has already
    recorded today. Each AttendanceLog row = one tap event (either TIME IN
    or TIME OUT). Failed scans live in a different table and are NOT counted.
    """
    if today is None:
        today = date.today()
    return (
        db.query(models.AttendanceLog)
        .filter(
            models.AttendanceLog.user_id == user_id,
            models.AttendanceLog.log_date == today,
        )
        .count()
    )


def record_successful_attendance(db: Session, user_id: int, current_time=None):
    """
    Record a SUCCESSFUL attendance tap as a new AttendanceLog row and return
    (status_message, log_time_str).

    Alternates TIME IN / TIME OUT based on the count of successful taps
    already recorded today for this user. Failed/error taps never call this
    helper, so they can't advance the sequence.

    Each call creates ONE row so entries and exits remain as separate records
    (1st tap → TIME IN row, 2nd tap → TIME OUT row, 3rd tap → TIME IN row, …).

    Returns:
        (status_message, log_time_str)
          status_message: "TIME IN" or "TIME OUT"
          log_time_str:   formatted wall-clock time of this event
    """
    if current_time is None:
        current_time = datetime.now()
    today = date.today()

    prior_taps = count_successful_taps_today(db, user_id, today)

    # Even count (0, 2, 4, ...) → this successful tap is TIME IN.
    # Odd  count (1, 3, 5, ...) → this successful tap is TIME OUT.
    is_time_out = (prior_taps % 2 == 1)

    new_log = models.AttendanceLog(
        user_id=user_id,
        time_in=current_time,   # event timestamp (column name kept for compat)
        log_date=today,
        log_type=(
            models.LogTypeEnum.time_out if is_time_out
            else models.LogTypeEnum.time_in
        ),
    )
    db.add(new_log)
    db.commit()
    db.refresh(new_log)

    status_message = "TIME OUT" if is_time_out else "TIME IN"
    return status_message, new_log.time_in.strftime("%I:%M:%S %p")


# ── PHONE / SCREEN DETECTION ─────────────────────────────────────────────────
def detect_phone_in_frame(frame) -> tuple:
    """
    Quick check for phones/laptops held up to the camera (spoofing via screen).
    Uses the YOLOv8n object detector (already loaded as face_system.object_detector).
    Only checks COCO classes 63 (laptop) and 67 (cell phone) for speed.
    Returns: (is_phone_detected: bool, confidence: float, object_name: str)
    """
    if face_system.object_detector is None:
        return False, 0.0, ""
    try:
        results = face_system.object_detector(
            frame, verbose=False, conf=0.45,
            classes=[63, 67]   # laptop=63, cell phone=67 only — fast filter
        )
        if not results:
            return False, 0.0, ""
        for result in results:
            if hasattr(result, 'boxes') and result.boxes is not None:
                for box in result.boxes:
                    cls_id   = int(box.cls[0])
                    conf_val = float(box.conf[0])
                    name     = {63: "laptop", 67: "cell phone"}.get(cls_id, "screen")
                    print(f"📱 Screen-spoof detected: {name} (conf={conf_val:.2f})")
                    return True, conf_val, name
        return False, 0.0, ""
    except Exception as e:
        print(f"Phone detection error: {e}")
        return False, 0.0, ""


# ── VISITOR MODE STATE ────────────────────────────────────────────────────────
visitor_mode_state = {
    "active": False,
    "guard_name": None,
    "guard_rfid": None,
    "activated_at": 0.0,
    "timeout_seconds": 120,   # visitor mode expires after 2 minutes if unused
}

def activate_visitor_mode(guard_name: str, guard_rfid: str):
    visitor_mode_state["active"]       = True
    visitor_mode_state["guard_name"]   = guard_name
    visitor_mode_state["guard_rfid"]   = guard_rfid
    visitor_mode_state["activated_at"] = time.time()
    print(f"👮 Visitor mode activated by {guard_name} ({guard_rfid})")

def deactivate_visitor_mode():
    visitor_mode_state["active"]       = False
    visitor_mode_state["guard_name"]   = None
    visitor_mode_state["guard_rfid"]   = None
    visitor_mode_state["activated_at"] = 0.0
    print("👮 Visitor mode deactivated")

def is_visitor_mode_active() -> bool:
    if not visitor_mode_state["active"]:
        return False
    elapsed = time.time() - visitor_mode_state["activated_at"]
    if elapsed > visitor_mode_state["timeout_seconds"]:
        deactivate_visitor_mode()
        return False
    return True

def get_retention_days():
    """Get retention period from config file, default to 30 days"""
    try:
        if os.path.exists(RETENTION_CONFIG_FILE):
            with open(RETENTION_CONFIG_FILE, 'r') as f:
                days = int(f.read().strip())
                return max(1, days)  # Minimum 1 day
    except:
        pass
    return 30  # Default to 30 days

def set_retention_days(days):
    """Set retention period in config file"""
    try:
        days = max(1, int(days))  # Minimum 1 day
        with open(RETENTION_CONFIG_FILE, 'w') as f:
            f.write(str(days))
        return days
    except:
        return None

# --- Automated Cleanup Task for Configurable Retention ---
def automated_cleanup_task():
    """Automated task to clean up logs older than configured retention period"""
    try:
        db = SessionLocal()
        retention_days = get_retention_days()
        cutoff_date = datetime.now() - timedelta(days=retention_days)
        
        # Count logs to be deleted
        old_attendance_logs = db.query(models.AttendanceLog).filter(
            models.AttendanceLog.time_in < cutoff_date
        ).count()
        
        old_failed_scans = db.query(models.FailedScan).filter(
            models.FailedScan.timestamp < cutoff_date
        ).count()
        
        if old_attendance_logs > 0 or old_failed_scans > 0:
            # Delete old attendance logs
            db.query(models.AttendanceLog).filter(
                models.AttendanceLog.time_in < cutoff_date
            ).delete()
            
            # Delete old failed scans
            db.query(models.FailedScan).filter(
                models.FailedScan.timestamp < cutoff_date
            ).delete()
            
            db.commit()
            logger.info(f"🔄 Automated cleanup: Deleted {old_attendance_logs} attendance logs and {old_failed_scans} failed scans older than {retention_days} days")
        else:
            logger.info(f"🔄 Automated cleanup: No logs older than {retention_days} days found")
            
    except Exception as e:
        logger.error(f"❌ Error in automated cleanup task: {e}")
        if 'db' in locals():
            db.rollback()
    finally:
        if 'db' in locals():
            db.close()

def run_scheduler():
    """Run the scheduler in a separate thread"""
    # Schedule cleanup to run daily at 2:00 AM
    schedule.every().day.at("02:00").do(automated_cleanup_task)
    
    logger.info("📅 Automated cleanup scheduled: Daily at 2:00 AM")
    
    while True:
        schedule.run_pending()
        time.sleep(60)  # Check every minute

# Start the scheduler in a background thread
scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
scheduler_thread.start()

# --- Helper function to get failure type ID ---
def get_failure_type_id(db: Session, failure_type_name: str):
    """Get failure type ID by name, create if doesn't exist"""
    failure_type = db.query(models.FailureType).filter(models.FailureType.name == failure_type_name).first()
    if not failure_type:
        # Create new failure type if it doesn't exist
        failure_type = models.FailureType(name=failure_type_name)
        db.add(failure_type)
        db.commit()
    return failure_type.id

# --- Helper function to log failed scans ---
def log_failed_scan(db: Session, scanned_id: str, failure_type: str, failure_reason: str, image_path: str = None):
    """Log a failed scan attempt to the database"""
    try:
        failure_type_id = get_failure_type_id(db, failure_type)
        failed_scan = models.FailedScan(
            scanned_id=scanned_id,
            failure_type_id=failure_type_id,
            failure_reason=failure_reason,
            image_path=image_path
        )
        db.add(failed_scan)
        db.commit()
        print(f"📝 Logged failed scan: {failure_type} - {failure_reason}")
    except Exception as e:
        print(f"❌ Error logging failed scan: {e}")
        db.rollback()

# --- Database and App Initialization ---
models.Base.metadata.create_all(bind=engine)


# ── LIGHTWEIGHT SCHEMA MIGRATION ─────────────────────────────────────────────
# Adds the `log_type` column to `attendance_logs` on existing databases that
# were created before the per-tap refactor (entries + exits are now stored
# as separate rows rather than a single row with both `time_in` + `time_out`).
# Safe to run on every startup — becomes a no-op once the column exists.
# Legacy rows are backfilled so history still renders correctly:
#   - row with time_out filled  → treated as a TIME OUT record
#   - row with only time_in     → treated as a TIME IN record
def _run_attendance_log_migration():
    try:
        with engine.begin() as conn:
            # 1) Add column if it doesn't exist (MySQL 8+ supports IF NOT EXISTS).
            try:
                conn.exec_driver_sql(
                    "ALTER TABLE attendance_logs "
                    "ADD COLUMN log_type ENUM('time_in','time_out') "
                    "NOT NULL DEFAULT 'time_in'"
                )
                print("🛠️  Migration: added `log_type` to attendance_logs")
            except Exception as add_err:
                # Column probably already exists — not a failure.
                if "Duplicate column" in str(add_err) or "exists" in str(add_err).lower():
                    pass
                else:
                    # Unknown error — log but continue startup.
                    print(f"⚠️  Migration note (add column): {add_err}")

            # 2) Backfill: split any legacy single-row IN/OUT pair into two
            #    rows so the new parity rule reads consistent history.
            try:
                # Count rows that still look like "legacy" (have time_out set)
                legacy_count = conn.exec_driver_sql(
                    "SELECT COUNT(*) FROM attendance_logs WHERE time_out IS NOT NULL"
                ).scalar()
                if legacy_count and legacy_count > 0:
                    # Duplicate each legacy row as a TIME OUT event, then clear
                    # the time_out column so the original row stands as TIME IN.
                    conn.exec_driver_sql(
                        "INSERT INTO attendance_logs "
                        "(user_id, log_date, time_in, time_out, log_type) "
                        "SELECT user_id, log_date, time_out, NULL, 'time_out' "
                        "FROM attendance_logs "
                        "WHERE time_out IS NOT NULL"
                    )
                    conn.exec_driver_sql(
                        "UPDATE attendance_logs "
                        "SET log_type = 'time_in', time_out = NULL "
                        "WHERE time_out IS NOT NULL"
                    )
                    print(
                        f"🛠️  Migration: split {legacy_count} legacy IN/OUT "
                        f"rows into separate TIME IN and TIME OUT records"
                    )
            except Exception as backfill_err:
                print(f"⚠️  Migration note (backfill): {backfill_err}")
    except Exception as e:
        print(f"❌ Attendance-log migration skipped: {e}")


_run_attendance_log_migration()


app = FastAPI()

# --- Global Shutdown Event ---
shutdown_event = threading.Event()

@app.on_event("startup")
async def startup_event():
    print("Application startup...")

@app.on_event("shutdown")
def shutdown_event_handler():
    print("Application shutdown: Signaling background threads to exit...")
    shutdown_event.set()

# --- CORS, Static Files, Templates, DB Dependency ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://0.0.0.0:3000",
        # Add your Raspberry Pi's IP address here
        "http://192.168.1.100:3000",  # Replace with your Pi's actual IP
        "http://192.168.1.101:3000",  # Common Pi IP range
        "http://192.168.1.102:3000",  # Common Pi IP range
        "http://raspberrypi.local:3000",  # Pi's hostname
        "*"  # Temporarily allow all origins for testing
    ],
    allow_credentials=True, 
    allow_methods=["*"], 
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/database", StaticFiles(directory="database"), name="database")
templates = Jinja2Templates(directory="templates")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- AI Model Initialization ---
print("Initializing Face Recognition System...")
face_system = FaceRecognitionSystem()
face_system.build_database('database')
print("System Initialized.")

# --- Routes ---
@app.get("/")
async def read_root():
    return {
        "status": "healthy",
        "message": "Face Recognition Server is running",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/connection_test")
async def connection_test():
    """Test endpoint for Raspberry Pi to verify connection"""
    return {
        "status": "SUCCESS",
        "message": "Connection established successfully!",
        "server_info": {
            "name": "Face Recognition Server",
            "version": "1.0",
            "timestamp": datetime.now().isoformat()
        }
    }

@app.get("/get_users")
async def get_users(db: Session = Depends(get_db)):
    """Get all users from database for Raspberry Pi ID selection"""
    try:
        users = db.query(models.User).join(models.Department, models.User.department_id == models.Department.id, isouter=True).all()
        user_list = []
        
        for user in users:
            user_data = {
                "id_no": user.id_no,
                "full_name": user.full_name,
                "role": user.role.value if user.role else "unknown",
                "department": user.department.name if user.department else "Unknown",
                "folder_name": user.folder_name,
                "image_path": user.image_path
            }
            user_list.append(user_data)
        
        print(f"📋 Fetched {len(user_list)} users for Raspberry Pi")
        return user_list
        
    except Exception as e:
        print(f"❌ Error fetching users: {e}")
        return []

@app.get("/get_departments")
async def get_departments(db: Session = Depends(get_db)):
    """Get all departments from database for registration dropdown"""
    try:
        departments = db.query(models.Department).all()
        department_list = []
        
        for dept in departments:
            department_list.append({
                "id": dept.id,
                "name": dept.name
            })
        return {"success": True, "departments": department_list}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.get("/get_users_json")
async def get_users_with_json_images(db: Session = Depends(get_db)):
    """Get all users with images in JSON format (Base64 encoded)"""
    try:
        users = db.query(models.User).join(models.Department, models.User.department_id == models.Department.id, isouter=True).all()
        user_list = []
        
        for user in users:
            # Convert image to JSON format
            image_json = None
            if user.image_path:
                # Construct full path to image file
                image_file_path = f"database/{user.folder_name}/{user.folder_name}.jpg"
                if os.path.exists(image_file_path):
                    image_json = ImageJSONConverter.image_file_to_json(image_file_path)
            
            user_data = {
                "id_no": user.id_no,
                "full_name": user.full_name,
                "role": user.role.value if user.role else "unknown",
                "department": user.department.name if user.department else "Unknown",
                "folder_name": user.folder_name,
                "image_path": user.image_path,
                "image_json": image_json  # New JSON image data
            }
            user_list.append(user_data)
        
        print(f"📋 Fetched {len(user_list)} users with JSON images")
        return user_list
        
    except Exception as e:
        print(f"❌ Error fetching users with JSON images: {e}")
        return []

@app.get("/get_attendance_stats")
async def get_attendance_stats(date: str = None, db: Session = Depends(get_db)):
    """
    Per-day dashboard statistics.

    Card → value mapping:
      total_entries     → successful TIME IN  records today
      total_exit        → successful TIME OUT records today
      total_logs        → all successful attendance records today (IN + OUT)
      students_entered  → TIME IN records today for users whose role = student
      staff_entered     → TIME IN records today for users whose role = staff
      failed_scans      → failed scan attempts today
    """
    try:
        if not date:
            date = datetime.today().date()
        else:
            date = datetime.strptime(date, "%Y-%m-%d").date()

        # Delegate to the shared helper so REST and WebSocket payloads
        # always agree on shape and semantics.
        stats = compute_daily_stats(db, date)
        stats["date"] = date.isoformat()

        print(f"📊 Stats for {date}: {stats}")
        return stats

    except Exception as e:
        print(f"❌ Error fetching attendance stats: {e}")
        return {
            "total_entries": 0,
            "total_exit": 0,
            "total_logs": 0,
            "students_entered": 0,
            "staff_entered": 0,
            "failed_scans": 0,
            "date": date.isoformat() if date else "unknown",
        }

@app.get("/get_all_time_stats")
async def get_all_time_stats(db: Session = Depends(get_db)):
    """All-time statistics (same card mapping as /get_attendance_stats)."""
    try:
        logs = db.query(models.AttendanceLog).all()

        total_entries = 0
        total_exit = 0
        students_entered = 0
        staff_entered = 0

        for log in logs:
            is_entry = (
                log.log_type == models.LogTypeEnum.time_in
                if log.log_type is not None
                else True
            )
            if is_entry:
                total_entries += 1
                try:
                    if log.user and log.user.role:
                        if log.user.role.value == 'student':
                            students_entered += 1
                        elif log.user.role.value == 'staff':
                            staff_entered += 1
                except Exception:
                    pass
            else:
                total_exit += 1

        total_logs = total_entries + total_exit
        failed_scans = db.query(models.FailedScan).count()

        stats = {
            "total_entries": total_entries,
            "total_exit": total_exit,
            "total_logs": total_logs,
            "students_entered": students_entered,
            "staff_entered": staff_entered,
            "failed_scans": failed_scans,
            "date": "all-time",
        }

        print(f"📊 All-time stats: {stats}")
        return stats

    except Exception as e:
        print(f"❌ Error fetching all-time stats: {e}")
        return {
            "total_entries": 0,
            "total_exit": 0,
            "total_logs": 0,
            "students_entered": 0,
            "staff_entered": 0,
            "failed_scans": 0,
            "date": "all-time",
        }

@app.get("/get_failed_scans")
async def get_failed_scans(date: str = None, limit: int = 50, db: Session = Depends(get_db)):
    """Get detailed failed scan information"""
    try:
        query = db.query(models.FailedScan).join(models.FailureType, models.FailedScan.failure_type_id == models.FailureType.id, isouter=True)
        
        if date:
            target_date = datetime.strptime(date, "%Y-%m-%d").date()
            query = query.filter(
                models.FailedScan.timestamp >= datetime.combine(target_date, datetime.min.time()),
                models.FailedScan.timestamp < datetime.combine(target_date + timedelta(days=1), datetime.min.time())
            )
        
        failed_scans = query.order_by(models.FailedScan.timestamp.desc()).limit(limit).all()
        
        result = []
        for scan in failed_scans:
            result.append({
                "id": scan.id,
                "scanned_id": scan.scanned_id,
                "failure_type": scan.failure_type_rel.name if scan.failure_type_rel else "Unknown",
                "failure_reason": scan.failure_reason,
                "image_path": scan.image_path,
                "timestamp": scan.timestamp.isoformat()
            })
        
        return {"failed_scans": result, "count": len(result)}
        
    except Exception as e:
        print(f"❌ Error fetching failed scans: {e}")
        return {"failed_scans": [], "count": 0}

@app.get("/get_recent_logs")
async def get_recent_logs(limit: int = 20, db: Session = Depends(get_db)):
    """
    Return a unified feed of the most-recent activity (successful attendance
    entries + failed scans) for the dashboard's "Recent Logs" panel.
    Entries are sorted newest-first.
    """
    try:
        limit = max(1, min(int(limit), 100))

        attendance = (
            db.query(models.AttendanceLog)
            .order_by(models.AttendanceLog.time_in.desc())
            .limit(limit)
            .all()
        )

        failed = (
            db.query(models.FailedScan)
            .join(
                models.FailureType,
                models.FailedScan.failure_type_id == models.FailureType.id,
                isouter=True,
            )
            .order_by(models.FailedScan.timestamp.desc())
            .limit(limit)
            .all()
        )

        entries = []

        for log in attendance:
            if not log.user:
                continue
            # Each row is one tap event. Its timestamp lives in `time_in`;
            # the action is decided by `log_type` (with a safe fallback so
            # legacy rows still render correctly).
            ts = log.time_in
            is_exit = (log.log_type == models.LogTypeEnum.time_out)
            action = "TIME OUT" if is_exit else "TIME IN"
            role_val = None
            try:
                role_val = log.user.role.value if log.user.role else None
            except Exception:
                role_val = None
            entries.append({
                "id": f"att-{log.id}",
                "type": "attendance",
                "log_type": "time_out" if is_exit else "time_in",
                "full_name": log.user.full_name,
                "role": role_val,
                "department": (
                    log.user.department.name if log.user.department else None
                ),
                "id_no": log.user.id_no,
                "status": action,
                "success": True,
                "failure_reason": None,
                "timestamp": ts.isoformat() if ts else None,
                "image_path": log.user.image_path or None,
            })

        for scan in failed:
            ftype = (
                scan.failure_type_rel.name
                if scan.failure_type_rel else "Unknown"
            )
            entries.append({
                "id": f"fail-{scan.id}",
                "type": "failed",
                "log_type": "failed",
                "full_name": "Unknown",
                "role": None,
                "department": None,
                "id_no": scan.scanned_id or None,
                "status": "FAILED",
                "success": False,
                "failure_reason": scan.failure_reason or ftype,
                "timestamp": scan.timestamp.isoformat() if scan.timestamp else None,
                "image_path": scan.image_path or None,
            })

        entries.sort(
            key=lambda e: e.get("timestamp") or "",
            reverse=True,
        )
        entries = entries[:limit]

        return {"logs": entries, "count": len(entries)}

    except Exception as e:
        print(f"❌ Error fetching recent logs: {e}")
        return {"logs": [], "count": 0}


def _csv_response(rows, header, filename_base):
    """Build UTF-8 CSV (with BOM for Excel) as a streaming response."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for row in rows:
        w.writerow(row)
    raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
    fname = f"{filename_base}_{date.today().strftime('%Y-%m-%d')}.csv"
    return StreamingResponse(
        io.BytesIO(raw),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/export/csv")
def export_complete_audit_csv(db: Session = Depends(get_db)):
    """Export combined attendance logs and failed scans as one CSV (two sections)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["FATHER SATURNINO URIOS UNIVERSITY — COMPLETE AUDIT LOG (CSV)"])
    w.writerow(["Generated on", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    w.writerow([])

    w.writerow(["=== ATTENDANCE LOGS ==="])
    w.writerow(["Log ID", "Full Name", "ID Number", "Role", "Department", "Date", "Time In", "Time Out"])
    logs = db.query(models.AttendanceLog).order_by(models.AttendanceLog.time_in.desc()).all()
    if not logs:
        w.writerow(["(no attendance records)"])
    else:
        # Re-write header for this section to include the per-row action type.
        w.writerow([
            "Log ID", "Full Name", "ID Number", "Role", "Department",
            "Date", "Type", "Time",
        ])
        for log in logs:
            if log.user:
                action = (
                    "TIME OUT"
                    if log.log_type == models.LogTypeEnum.time_out
                    else "TIME IN"
                )
                w.writerow([
                    str(log.id),
                    log.user.full_name,
                    log.user.id_no,
                    log.user.role.value.title(),
                    log.user.department.name if log.user.department else "Unknown",
                    log.log_date.strftime("%Y-%m-%d"),
                    action,
                    log.time_in.strftime("%I:%M:%S %p"),
                ])
    w.writerow([f"Total attendance records: {len(logs)}"])
    w.writerow([])

    w.writerow(["=== FAILED SCANS ==="])
    w.writerow(["Scan ID", "Scanned ID", "Failure Type", "Failure Reason", "Timestamp"])
    failed_scans = (
        db.query(models.FailedScan)
        .join(models.FailureType, models.FailedScan.failure_type_id == models.FailureType.id, isouter=True)
        .order_by(models.FailedScan.timestamp.desc())
        .all()
    )
    if not failed_scans:
        w.writerow(["(no failed scan records)"])
    else:
        for scan in failed_scans:
            w.writerow([
                str(scan.id),
                scan.scanned_id or "N/A",
                scan.failure_type_rel.name if scan.failure_type_rel else "Unknown",
                scan.failure_reason or "N/A",
                scan.timestamp.strftime("%Y-%m-%d %I:%M:%S %p"),
            ])
    w.writerow([f"Total failed scans: {len(failed_scans)}"])

    raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
    fname = f"complete_audit_log_{date.today().strftime('%Y-%m-%d')}.csv"
    return StreamingResponse(
        io.BytesIO(raw),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/export/attendance")
def export_attendance_logs_csv(db: Session = Depends(get_db)):
    """Export attendance logs as CSV."""
    logs = db.query(models.AttendanceLog).order_by(models.AttendanceLog.time_in.desc()).all()
    # Each row is a single tap event — one of TIME IN or TIME OUT.
    header = ["Log ID", "Full Name", "ID Number", "Role", "Department", "Date", "Type", "Time"]
    rows = []
    for log in logs:
        if log.user:
            action = (
                "TIME OUT"
                if log.log_type == models.LogTypeEnum.time_out
                else "TIME IN"
            )
            rows.append([
                str(log.id),
                log.user.full_name,
                log.user.id_no,
                log.user.role.value.title(),
                log.user.department.name if log.user.department else "Unknown",
                log.log_date.strftime("%Y-%m-%d"),
                action,
                log.time_in.strftime("%I:%M:%S %p"),
            ])
    return _csv_response(rows, header, "attendance_logs")


@app.get("/export/failed-scans")
def export_failed_scans_csv(db: Session = Depends(get_db)):
    """Export failed scans as CSV."""
    failed_scans = (
        db.query(models.FailedScan)
        .join(models.FailureType, models.FailedScan.failure_type_id == models.FailureType.id, isouter=True)
        .order_by(models.FailedScan.timestamp.desc())
        .all()
    )
    header = ["Scan ID", "Scanned ID", "Failure Type", "Failure Reason", "Timestamp"]
    rows = []
    for scan in failed_scans:
        rows.append([
            str(scan.id),
            scan.scanned_id or "N/A",
            scan.failure_type_rel.name if scan.failure_type_rel else "Unknown",
            scan.failure_reason or "N/A",
            scan.timestamp.strftime("%Y-%m-%d %I:%M:%S %p"),
        ])
    return _csv_response(rows, header, "failed_scans")


@app.get("/audit-retention")
async def get_audit_retention_info(db: Session = Depends(get_db)):
    """Get audit log retention information (configurable policy)"""
    try:
        # Get current retention period
        retention_days = get_retention_days()
        cutoff_date = datetime.now() - timedelta(days=retention_days)
        
        # Count logs within retention period (recent logs to keep)
        recent_attendance_logs = db.query(models.AttendanceLog).filter(
            models.AttendanceLog.time_in >= cutoff_date
        ).count()
        
        recent_failed_scans = db.query(models.FailedScan).filter(
            models.FailedScan.timestamp >= cutoff_date
        ).count()
        
        # Count logs beyond retention period (old logs to delete)
        old_attendance_logs = db.query(models.AttendanceLog).filter(
            models.AttendanceLog.time_in < cutoff_date
        ).count()
        
        old_failed_scans = db.query(models.FailedScan).filter(
            models.FailedScan.timestamp < cutoff_date
        ).count()
        
        return {
            "retention_period_days": retention_days,
            "current_date": datetime.now().isoformat(),
            "retention_cutoff_date": cutoff_date.isoformat(),
            "logs_within_retention": {
                "attendance_logs": recent_attendance_logs,
                "failed_scans": recent_failed_scans,
                "total": recent_attendance_logs + recent_failed_scans
            },
            "logs_beyond_retention": {
                "attendance_logs": old_attendance_logs,
                "failed_scans": old_failed_scans,
                "total": old_attendance_logs + old_failed_scans
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting audit retention info: {e}")
        return {"error": str(e)}

@app.post("/cleanup-old-logs")
async def cleanup_old_logs(db: Session = Depends(get_db)):
    """Manually trigger cleanup of logs older than configured retention period"""
    try:
        # Get current retention period
        retention_days = get_retention_days()
        cutoff_date = datetime.now() - timedelta(days=retention_days)
        
        # Count logs to be deleted
        old_attendance_logs = db.query(models.AttendanceLog).filter(
            models.AttendanceLog.time_in < cutoff_date
        ).count()
        
        old_failed_scans = db.query(models.FailedScan).filter(
            models.FailedScan.timestamp < cutoff_date
        ).count()
        
        # Delete old attendance logs
        db.query(models.AttendanceLog).filter(
            models.AttendanceLog.time_in < cutoff_date
        ).delete()
        
        # Delete old failed scans
        db.query(models.FailedScan).filter(
            models.FailedScan.timestamp < cutoff_date
        ).delete()
        
        db.commit()
        
        logger.info(f"Cleaned up {old_attendance_logs} attendance logs and {old_failed_scans} failed scans older than {retention_days} days")
        
        return {
            "success": True,
            "message": f"Successfully cleaned up {old_attendance_logs + old_failed_scans} old log entries",
            "deleted": {
                "attendance_logs": old_attendance_logs,
                "failed_scans": old_failed_scans,
                "total": old_attendance_logs + old_failed_scans
            },
            "retention_period_days": retention_days,
            "retention_cutoff_date": cutoff_date.isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error cleaning up old logs: {e}")
        db.rollback()
        return {"success": False, "error": str(e)}

@app.get("/retention-config")
async def get_retention_config():
    """Get current retention period configuration"""
    try:
        retention_days = get_retention_days()
        return {
            "retention_period_days": retention_days,
            "success": True
        }
    except Exception as e:
        return {"error": str(e), "success": False}

@app.post("/retention-config")
async def set_retention_config(days: int = Form(...)):
    """Set retention period configuration"""
    try:
        if days < 1:
            return {"error": "Retention period must be at least 1 day", "success": False}
        
        if days > 365:
            return {"error": "Retention period cannot exceed 365 days", "success": False}
        
        retention_days = set_retention_days(days)
        if retention_days:
            return {
                "message": f"Retention period updated to {retention_days} days",
                "retention_period_days": retention_days,
                "success": True
            }
        else:
            return {"error": "Failed to update retention period", "success": False}
    except Exception as e:
        return {"error": str(e), "success": False}

@app.post("/token")
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """SIMPLE LOGIN - NO PASSWORD HASHING"""
    from jose import jwt
    from datetime import datetime, timedelta
    
    # Find admin user
    admin = db.query(models.Admin).filter(models.Admin.username == form_data.username).first()
    if not admin:
        admin = db.query(models.Admin).filter(models.Admin.email == form_data.username).first()
    
    if not admin:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, 
            detail="Incorrect username/email or password", 
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    # PASSWORD CHECK - Support both hashed and TEMP passwords
    stored_password = admin.hashed_password
    
    if stored_password.startswith("TEMP_"):
        password_valid = (form_data.password == stored_password[5:])
    else:
        # Use auth module to verify hashed password
        password_valid = auth.verify_password(form_data.password, stored_password)
    
    if not password_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, 
            detail="Incorrect username/email or password", 
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    # Generate JWT token directly (bypass auth module)
    SECRET_KEY = "your-very-secret-key-that-no-one-knows"
    ALGORITHM = "HS256"
    
    expire = datetime.utcnow() + timedelta(minutes=30)
    to_encode = {"sub": admin.username, "exp": expire}
    access_token = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/verify-email")
async def verify_email(email: str = Form(...), db: Session = Depends(get_db)):
    """Verify if email exists in admin database"""
    try:
        admin = db.query(models.Admin).filter(models.Admin.email == email).first()
        if not admin:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Email not found")
        
        return {"message": "Email verified successfully", "username": admin.username}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

@app.post("/reset-password")
async def reset_password(email: str = Form(...), new_password: str = Form(...), db: Session = Depends(get_db)):
    """Reset admin password after email verification"""
    try:
        # Find admin by email
        admin = db.query(models.Admin).filter(models.Admin.email == email).first()
        if not admin:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Email not found")
        
        # Hash the new password
        hashed_password = auth.get_password_hash(new_password)
        
        # Update the password in database
        admin.hashed_password = hashed_password
        db.commit()
        
        return {"message": "Password updated successfully"}
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

# --- HARDWARE INTEGRATION ENDPOINTS ---
@app.post("/ping_test")
async def ping_test_with_image(image: UploadFile = File(...)):
    print(f"\n--- PING TEST INITIATED ---")
    print(f"✅ Received image '{image.filename}' from a client.")
    print(f"✅ Connection is working successfully!")
    print(f"---------------------------\n")
    return {"status": "SUCCESS", "message": "Image received successfully by the server."}

@app.post("/verify")
async def verify_entry(id_no: str = Form(...), image: UploadFile = File(...), db: Session = Depends(get_db)):
    print(f"\n--- Verification Request Received ---")
    print(f"Scanned ID No: {id_no}")
    print(f"Image filename: {image.filename}")
    print(f"Image content type: {image.content_type}")
    
    contents = await image.read()
    print(f"Image size: {len(contents)} bytes")
    
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    print(f"Decoded frame shape: {frame.shape}")
    
    recognized_user = None
    try:
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        print("Running YOLOv8 face detection...")
        # OPTIMIZATION: Reduced image size from 320 → 256 → 224 for faster detection
        # 224 is optimal balance between speed and accuracy for face detection
        results = face_system.detector(frame, verbose=False, imgsz=224)
        
        if results and results[0].boxes.data.tolist():
            detections = results[0].boxes.data.tolist()
            print(f"YOLOv8 detected {len(detections)} faces")
            
            detection = detections[0]  # Take first detection
            x1, y1, x2, y2, confidence, _ = detection
            print(f"Face detection box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}), confidence: {confidence:.3f}")
            
            # ANTI-SPOOFING: Check if this is a live face
            print("Running anti-spoofing liveness detection...")
            is_live, liveness_reason = face_system.detect_liveness(frame, (x1, y1, x2, y2))
            print(f"Liveness check result: {is_live} - {liveness_reason}")
            
            if not is_live:
                print(f"🚫 SPOOFING DETECTED: {liveness_reason}")
                # Log failed scan due to spoofing
                log_failed_scan(db, id_no, "Spoofing Detected", f"Photo/fake face detected")
                
                return {
                    "status": "FAIL_SPOOFING_DETECTED",
                    "message": "Photo or fake face detected. Please use a live camera.",
                    "failure_reason": f"Spoofing detected - {liveness_reason}",
                    "timestamp": datetime.now().isoformat()
                }
            
            face_image = frame_pil.crop((int(x1), int(y1), int(x2), int(y2)))
            print(f"Cropped face image size: {face_image.size}")
            
            print("Getting FaceNet embedding...")
            current_embedding = face_system.get_embedding(face_image)
            
            if current_embedding is not None:
                print("Comparing with known faces...")
                best_match_name, min_distance = None, float('inf')
                
                for name, known_embedding in face_system.known_face_embeddings.items():
                    dist = (current_embedding - known_embedding).norm().item()
                    print(f"Distance to {name}: {dist:.3f}")
                    if dist < min_distance:
                        min_distance, best_match_name = dist, name
                
                print(f"Best match: {best_match_name} with distance: {min_distance:.3f}")
                
                if best_match_name and min_distance < 1.0:  # Balanced threshold
                    recognized_user = db.query(models.User).filter(models.User.folder_name == best_match_name).first()
                    if recognized_user:
                        print(f"Face Recognized As: {recognized_user.full_name} ({recognized_user.id_no})")
                else:
                    print(f"No confident match found (best distance: {min_distance:.3f}, threshold: 1.0)")
            else:
                print("Failed to get FaceNet embedding")
        else:
            print("No faces detected by YOLOv8")
            
    except Exception as e:
        print(f"An error occurred during face recognition: {e}")
        import traceback
        traceback.print_exc()
    scanned_user = db.query(models.User).filter(models.User.id_no == id_no).first()
    if not scanned_user:
        print("❌ Final Result: FAIL (Scanned ID does not exist in database)")
        log_failed_scan(db, id_no, "ID Not Found", f"Scanned ID '{id_no}' does not exist in database")
        return {"status": "FAIL_ID_NOT_FOUND"}
    
    # Check if YOLOv8 detected any faces at all
    faces_detected = False
    try:
        if results and results[0].boxes.data.tolist():
            faces_detected = True
    except:
        faces_detected = False
    
    if not faces_detected:
        print("❌ Final Result: FAIL (No face detected in image)")
        # Note: Not logging as failed scan - no face detected is not a security issue
        return {"status": "FAIL_NO_FACE"}
    
    if not recognized_user:
        print("❌ Final Result: MISMATCH (ID and face do not match)")
        log_failed_scan(db, id_no, "Face Mismatch", f"Face mismatch - ID used ({id_no})")
        return {
            "status": "MISMATCH",
            "scanned_user": {
                "full_name": scanned_user.full_name,
                "id_no": scanned_user.id_no,
                "role": scanned_user.role.value,
                "department": scanned_user.department.name if scanned_user.department else "Unknown",
                "image_path": scanned_user.image_path,
                "folder_name": scanned_user.folder_name
            }
        }
    
    if scanned_user.id == recognized_user.id:
        # --- UPDATE ATTENDANCE LOG ---
        # Only reaches here on a SUCCESSFUL match (face + ID confirmed).
        # The helper counts prior successful taps today and alternates:
        #   even prior count → TIME IN, odd prior count → TIME OUT.
        # Failed scans take a different branch and never touch this path,
        # so they cannot advance the IN/OUT sequence.
        current_time = datetime.now()
        today = date.today()
        status_message, log_time = record_successful_attendance(
            db, recognized_user.id, current_time
        )
        print(f"✅ {recognized_user.full_name} recorded {status_message} at {log_time}")
        print("✅ Final Result: SUCCESS (ID and Face match)")
        return {
            "status": "SUCCESS",
            "user": {
                "full_name": recognized_user.full_name,
                "id_no": recognized_user.id_no,
                "role": recognized_user.role.value,
                "department": recognized_user.department.name if recognized_user.department else "Unknown",
                "image_path": recognized_user.image_path,
                "folder_name": recognized_user.folder_name
            },
            "attendance": {
                "action": status_message,
                "time": log_time,
                "date": today.strftime("%Y-%m-%d")
            }
        }
    else:
        print(f"❌ Final Result: MISMATCH (Scanned ID '{scanned_user.full_name}' but face is '{recognized_user.full_name}')")
        log_failed_scan(db, id_no, "Face Mismatch", f"Face mismatch - ID used ({id_no})")
        return {
            "status": "MISMATCH",
            "scanned_user": {
                "full_name": scanned_user.full_name,
                "id_no": scanned_user.id_no,
                "role": scanned_user.role.value,
                "department": scanned_user.department.name if scanned_user.department else "Unknown",
                "image_path": scanned_user.image_path,
                "folder_name": scanned_user.folder_name
            }
        }

@app.post("/log_failed_scan")
async def log_failed_scan_endpoint(
    scanned_id: str = Body(...),
    failure_type: str = Body(...),
    failure_reason: str = Body(...),
    db: Session = Depends(get_db)
):
    """
    Log a failed scan attempt (called from frontend when mismatch is detected)
    """
    try:
        log_failed_scan(db, scanned_id, failure_type, failure_reason)
        return {
            "status": "SUCCESS",
            "message": "Failed scan logged successfully"
        }
    except Exception as e:
        print(f"❌ Error logging failed scan: {e}")
        return {
            "status": "ERROR",
            "message": str(e)
        }

def compute_daily_stats(db, day=None) -> dict:
    """
    Single source of truth for the dashboard stat payload.

    Returns the SAME shape as `/get_attendance_stats`, including `total_exit`
    and `total_logs`. All WebSocket broadcasts must use this helper so the
    website doesn't receive a partial payload (which would briefly render
    `total_exit`/`total_logs` as 0 until the next REST refresh).

    Semantics (matching `/get_attendance_stats`):
      total_entries    → successful TIME IN rows today
      total_exit       → successful TIME OUT rows today
      total_logs       → total_entries + total_exit
      students_entered → TIME IN rows today where user.role == student
      staff_entered    → TIME IN rows today where user.role == staff
      failed_scans     → failed scan attempts today
    """
    if day is None:
        day = date.today()

    try:
        logs = (
            db.query(models.AttendanceLog)
            .filter(models.AttendanceLog.log_date == day)
            .all()
        )

        total_entries = 0
        total_exit = 0
        students_entered = 0
        staff_entered = 0

        for log in logs:
            # Legacy rows without a log_type default to TIME IN.
            is_entry = (
                log.log_type == models.LogTypeEnum.time_in
                if log.log_type is not None
                else True
            )
            if is_entry:
                total_entries += 1
                try:
                    if log.user and log.user.role:
                        if log.user.role.value == 'student':
                            students_entered += 1
                        elif log.user.role.value == 'staff':
                            staff_entered += 1
                except Exception:
                    pass
            else:
                total_exit += 1

        total_logs = total_entries + total_exit

        failed_scans = db.query(models.FailedScan).filter(
            models.FailedScan.timestamp >= datetime.combine(day, datetime.min.time()),
            models.FailedScan.timestamp < datetime.combine(day + timedelta(days=1), datetime.min.time())
        ).count()

        return {
            "total_entries": total_entries,
            "total_exit": total_exit,
            "total_logs": total_logs,
            "students_entered": students_entered,
            "staff_entered": staff_entered,
            "failed_scans": failed_scans,
        }
    except Exception as e:
        print(f"❌ compute_daily_stats failed: {e}")
        return {
            "total_entries": 0,
            "total_exit": 0,
            "total_logs": 0,
            "students_entered": 0,
            "staff_entered": 0,
            "failed_scans": 0,
        }


async def broadcast_to_arduino(command: str):
    """
    Broadcast command to Arduino via WebSocket connections
    Commands: SUCCESS, FAIL, OPEN_GATE, CLOSE_GATE
    """
    print(f"📡 Broadcasting to Arduino: {command}")
    
    for websocket in rfid_websocket_connections.copy():
        try:
            await websocket.send_text(command)
            print(f"✅ Sent '{command}' to Arduino bridge")
        except Exception as e:
            print(f"❌ Error sending to Arduino: {e}")
            rfid_websocket_connections.discard(websocket)

async def broadcast_scan_result(user_data: dict, attendance_data: dict, db):
    """
    Broadcast a verified gate-entry result to all WebSocket clients so the
    website always shows the same result that the Arduino received.
    This is called by /verify_gate_entry (acr_gate_bridge.py path) so that
    the website updates from the SINGLE authoritative decision rather than
    from a parallel /verify_face_first call that may race.
    """
    # Use the shared helper so the payload always contains the FULL stat
    # object (including total_exit / total_logs). Missing fields would
    # otherwise flash to 0 on the dashboard until the next REST refresh.
    stats = compute_daily_stats(db)

    latest_scan = {
        "full_name": user_data.get("full_name", "Unknown"),
        "id_no": user_data.get("id_no", ""),
        "department": user_data.get("department", "Unknown"),
        "image_path": user_data.get("image_path", ""),
        "role": user_data.get("role", ""),
        "status": attendance_data.get("action", "TIME IN"),
        "log_time": attendance_data.get("time", ""),
        "failure_reason": attendance_data.get("failure_reason", None),
    }

    payload = {
        "stats": stats,
        "latest_scan": latest_scan,
    }

    for websocket in rfid_websocket_connections.copy():
        try:
            await websocket.send_json(payload)
            print(f"📤 Broadcast scan result to website: {latest_scan['full_name']} - {latest_scan['status']}")
        except Exception as e:
            print(f"❌ Error broadcasting scan result: {e}")
            rfid_websocket_connections.discard(websocket)


async def broadcast_visitor_mode(active: bool, guard_name: str = None, guard_rfid: str = None):
    """Tell the website to switch into / out of Visitor Registration Mode."""
    payload = {
        "visitor_mode": {
            "active":     active,
            "guard_name": guard_name,
            "guard_rfid": guard_rfid,
        }
    }
    for websocket in rfid_websocket_connections.copy():
        try:
            await websocket.send_json(payload)
            print(f"📤 Broadcast visitor_mode active={active} (guard: {guard_name})")
        except Exception as e:
            print(f"❌ Error broadcasting visitor_mode: {e}")
            rfid_websocket_connections.discard(websocket)


@app.post("/verify_face_first")
async def verify_face_first(image: UploadFile = File(...), id_no: str = Form(None), db: Session = Depends(get_db)):
    """
    FAST VERIFICATION: Face Recognition First, Then ID Scan Confirmation
    1. Capture and recognize face immediately (FAST)
    2. Return recognized user info instantly
    3. Verify with ID scan for final confirmation (REQUIRED for attendance)
    
    Note: If id_no is not provided, face recognition happens but attendance is NOT logged yet.
          ID scan is required to complete the verification and log attendance.
    """
    print(f"\n--- FAST VERIFICATION: Face Recognition First ---")
    print(f"Image filename: {image.filename}")
    if id_no:
        print(f"Optional ID provided: {id_no}")
    
    contents = await image.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Reset anti-spoofing detection state for fresh verification
    # This prevents false positives from previous detection history
    face_system.reset_detection_state()
    print("🔄 Detection state reset for new verification")
    
    recognized_user = None
    try:
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # ── PHONE / SCREEN SPOOFING CHECK ────────────────────────────────────
        # Run before face recognition so a spoofing attempt is caught early.
        # Uses the fast YOLOv8n object detector (class 67=phone, 63=laptop).
        phone_found, phone_conf, phone_name = detect_phone_in_frame(frame)
        if phone_found:
            print(f"📱 PHONE DETECTED in frame ({phone_name}, conf={phone_conf:.2f}) — blocking")
            if id_no:
                log_failed_scan(db, id_no, "Spoofing Detected",
                                f"Screen spoofing attempt: {phone_name} detected (conf={phone_conf:.2f})")
            return {
                "status": "FAIL_PHONE_DETECTED",
                "message": f"Phone or screen detected. Please put down the {phone_name}.",
                "failure_reason": f"Screen spoof — {phone_name} detected (confidence {phone_conf:.0%})",
                "timestamp": datetime.now().isoformat(),
            }
        # ─────────────────────────────────────────────────────────────────────

        print("Running YOLOv8 face detection...")
        # OPTIMIZATION: Reduced image size from 320 → 256 → 224 for faster detection
        # 224 is optimal balance between speed and accuracy for face detection
        results = face_system.detector(frame, verbose=False, imgsz=224)
        
        if results and results[0].boxes.data.tolist():
            detections = results[0].boxes.data.tolist()
            print(f"YOLOv8 detected {len(detections)} faces")
            
            # UNIVERSITY FIX: If multiple faces, scan the LARGEST face (closest person)
            # This allows scanning even with people in background
            if len(detections) > 1:
                print(f"⚠️ Multiple faces detected ({len(detections)}). Selecting LARGEST face (closest person).")
                # Find the largest face by area (width * height)
                largest_detection = max(detections, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
                detection = largest_detection
                print(f"Selected face: ({largest_detection[0]:.1f}, {largest_detection[1]:.1f}, {largest_detection[2]:.1f}, {largest_detection[3]:.1f})")
            else:
                detection = detections[0]  # Take first detection if only one face
            x1, y1, x2, y2, confidence, _ = detection
            print(f"Face detection box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}), confidence: {confidence:.3f}")
            
            # FACE QUALITY CHECK: Ensure face is large enough and well-captured
            face_width = x2 - x1
            face_height = y2 - y1
            face_area = face_width * face_height
            frame_area = frame.shape[0] * frame.shape[1]
            face_ratio = face_area / frame_area
            
            print(f"Face size: {face_width:.1f}x{face_height:.1f}, Area ratio: {face_ratio:.3f}")
            
            # Reject if face is too small (less than 8% of frame) or detection confidence is too low
            if face_ratio < 0.08:
                print(f"❌ Face too small: {face_ratio:.3f} < 0.08 (only {face_ratio*100:.1f}% of frame)")
                return {"status": "FAIL_NO_FACE", "message": "Face too small or partially visible - please move closer"}
            
            if confidence < 0.6:
                print(f"❌ Detection confidence too low: {confidence:.3f} < 0.6")
                return {"status": "FAIL_NO_FACE", "message": "Face not clearly visible - please face the camera"}
            
            if face_width < 80 or face_height < 80:
                print(f"❌ Face dimensions too small: {face_width:.1f}x{face_height:.1f} (minimum 80x80)")
                return {"status": "FAIL_NO_FACE", "message": "Face too small - please move closer to camera"}
            
            print(f"✅ Face quality check passed: size={face_width:.1f}x{face_height:.1f}, ratio={face_ratio:.3f}, conf={confidence:.3f}")
            
            # ANTI-SPOOFING: Check if this is a live face
            print("Running anti-spoofing liveness detection...")
            is_live, liveness_reason = face_system.detect_liveness(frame, (x1, y1, x2, y2))
            print(f"Liveness check result: {is_live} - {liveness_reason}")
            
            if not is_live:
                print(f"🚫 LIVENESS CHECK FAILED: {liveness_reason}")
                # NOTE: Don't log this as a failed scan during continuous scanning
                # Liveness failures during scanning are often false positives (lighting, motion, etc.)
                # Only log spoofing attempts during confirmed identity verification (with ID)
                
                return {
                    "status": "FAIL_SPOOFING_DETECTED",
                    "message": "Photo or fake face detected. Please use a live camera.",
                    "failure_reason": f"Spoofing detected - {liveness_reason}",
                    "timestamp": datetime.now().isoformat()
                }
            
            face_image = frame_pil.crop((int(x1), int(y1), int(x2), int(y2)))
            print(f"Cropped face image size: {face_image.size}")
            
            print("Getting FaceNet embedding...")
            current_embedding = face_system.get_embedding(face_image)
            
            if current_embedding is not None:
                print("Comparing with known faces...")
                best_match_name, min_distance = None, float('inf')
                
                for name, known_embedding in face_system.known_face_embeddings.items():
                    dist = (current_embedding - known_embedding).norm().item()
                    if dist < min_distance:
                        min_distance, best_match_name = dist, name
                
                # ACCURACY IMPROVEMENT: Calculate second-best match for confidence margin
                sorted_matches = []
                for name, known_embedding in face_system.known_face_embeddings.items():
                    dist = (current_embedding - known_embedding).norm().item()
                    sorted_matches.append((name, dist))
                
                sorted_matches.sort(key=lambda x: x[1])  # Sort by distance (ascending)
                
                if len(sorted_matches) > 0:
                    best_match_name, min_distance = sorted_matches[0]
                    
                    # DEBUGGING: Show ALL distances to diagnose the issue
                    print("ALL MATCH DISTANCES:")
                    for name, dist in sorted_matches:
                        print(f"  - {name}: {dist:.3f}")
                    
                    # Calculate confidence margin if there's a second match
                    confidence_margin = 0.0
                    if len(sorted_matches) > 1:
                        second_best_distance = sorted_matches[1][1]
                        confidence_margin = second_best_distance - min_distance
                        print(f"Best match: {best_match_name} (distance: {min_distance:.3f})")
                        print(f"Second best: {sorted_matches[1][0]} (distance: {second_best_distance:.3f})")
                        print(f"Confidence margin: {confidence_margin:.3f}")
                    else:
                        print(f"Best match: {best_match_name} (distance: {min_distance:.3f}) [Only one user in database]")
                    
                    # FINAL BALANCED MATCHING: Optimized for real-world photo quality
                    # Threshold: 0.85 (very strict to prevent misidentification)
                    # Confidence margin: 0.10 (prevents similar-face confusion while allowing valid matches)
                    
                    # SECURITY FIX: Use very strict threshold (0.85) to prevent misidentification
                    # This ensures only very confident matches are accepted
                    if min_distance < 0.85:  # Very strict threshold to prevent false positives
                        # If only one person in database, still check if distance is reasonable
                        if len(sorted_matches) == 1:
                            recognized_user = db.query(models.User).filter(models.User.folder_name == best_match_name).first()
                            if recognized_user:
                                print(f"✅ Face Recognized As: {recognized_user.full_name} ({recognized_user.id_no}) [Only user - distance: {min_distance:.3f}]")
                        # If clear winner (reasonable margin), accept it
                        elif confidence_margin >= 0.10:
                            recognized_user = db.query(models.User).filter(models.User.folder_name == best_match_name).first()
                            if recognized_user:
                                print(f"✅ Face Recognized As: {recognized_user.full_name} ({recognized_user.id_no}) [High confidence - margin: {confidence_margin:.3f}]")
                        else:
                            # TOO AMBIGUOUS - Reject to prevent wrong person
                            # Better to say "not recognized" than identify wrong person!
                            print(f"⚠️ AMBIGUOUS MATCH: Margin too low ({confidence_margin:.3f} < 0.10)")
                            print(f"   Best: {best_match_name} ({min_distance:.3f})")
                            print(f"   Second: {sorted_matches[1][0]} ({sorted_matches[1][1]:.3f})")
                            print(f"   REJECTING to prevent misidentification of similar faces")
                            # Don't set recognized_user - system will show "Face not recognized"
                    else:
                        print(f"❌ No confident match found (best distance: {min_distance:.3f} >= threshold: 0.85)")
                else:
                    print(f"❌ No faces in database to compare against")
            else:
                print("Failed to get FaceNet embedding")
        else:
            print("❌ No faces detected by YOLOv8")
            # Note: Not logging as failed scan - no face detected is not a security issue
            return {"status": "FAIL_NO_FACE", "message": "No face detected in image"}
            
    except Exception as e:
        print(f"❌ Error during face recognition: {e}")
        import traceback
        traceback.print_exc()
        # Don't log system errors as failed scans - it's not the user's fault
        return {"status": "FAIL_SYSTEM_ERROR", "message": "Face recognition system error"}
    
    # If no face was recognized
    if not recognized_user: 
        # IMPORTANT: Distinguish between "poor scan quality" vs "definitely not in database"
        # Very narrow gray zone (0.85-0.95) - only for slight repositioning
        # Show "Face Not Recognized" for distances > 0.95 (not in database)
        
        if 'min_distance' in locals() and min_distance < 0.95:
            # Scan quality issue - person might be in database but angle/lighting is poor
            print(f"⚠️ Poor scan quality: Best distance {min_distance:.3f} is close but not confident")
            print(f"   Silently retrying - not logging as failed scan")
            return {
                "status": "FAIL_NO_FACE",  # Treat as "no face" to trigger silent retry
                "message": "Please position your face clearly in the camera"
            }
        else:
            # Definitely not in database - check cooldown before showing error
            current_time = time.time()
            cooldown_key = "face_not_recognized"  # Global cooldown for all failed recognitions
            
            # Check if we're still in cooldown period
            if cooldown_key in last_failed_recognition_time:
                time_since_last = current_time - last_failed_recognition_time[cooldown_key]
                if time_since_last < FAILED_RECOGNITION_COOLDOWN:
                    # Still in cooldown - silently retry instead of showing error
                    print(f"⏳ Cooldown active: {FAILED_RECOGNITION_COOLDOWN - time_since_last:.1f}s remaining")
                    return {
                        "status": "FAIL_NO_FACE",  # Silent retry during cooldown
                        "message": "Please position your face clearly in the camera"
                    }
            
            # Cooldown expired or first time - show error and update cooldown
            last_failed_recognition_time[cooldown_key] = current_time
            distance_info = f" (best distance: {min_distance:.3f})" if 'min_distance' in locals() else ""
            print(f"❌ Final Result: Face not recognized{distance_info}")
            log_failed_scan(db, id_no or "UNKNOWN", "Face Mismatch", "Face not found in database")
            return {
                "status": "FAIL_FACE_NOT_RECOGNIZED",
                "message": "Face not recognized in database"
            }
    
    # If ID was provided, verify it matches
    if id_no:
        if recognized_user.id_no != id_no:
            print(f"⚠️ ID Mismatch: Face says '{recognized_user.id_no}' but ID scan says '{id_no}'")
            log_failed_scan(db, id_no, "Face Mismatch", f"Face recognized as {recognized_user.full_name} but ID scanned as {id_no}")
            
            # Send FAIL command to Arduino (keep gate closed, red LED)
            await broadcast_to_arduino("FAIL")
            
            return {
                "status": "MISMATCH_WARNING",
                "message": "Face and ID don't match",
                "recognized_user": {
                    "full_name": recognized_user.full_name,
                    "id_no": recognized_user.id_no,
                    "role": recognized_user.role.value,
                    "department": recognized_user.department.name if recognized_user.department else "Unknown",
                },
                "scanned_id": id_no
            }
        
        # SUCCESS - ID matches face, log attendance.
        # Alternate TIME IN / TIME OUT based on successful-tap parity for today.
        # Failed paths above (no face, spoof, mismatch, low confidence) already
        # returned early, so they never reach this code and cannot alter the
        # sequence.
        current_time = datetime.now()
        today = date.today()
        status_message, log_time = record_successful_attendance(
            db, recognized_user.id, current_time
        )
        print(f"✅ {recognized_user.full_name} recorded {status_message} at {log_time}")
        print("✅ Final Result: SUCCESS - Face + ID Match!")
        
        # CRITICAL FIX: Reset anti-spoofing state after successful scan
        # This prevents false positives for the next person
        face_system.reset_detection_state()
        print("🔄 Anti-spoofing state reset - ready for next person")
        
        # ── RACE-CONDITION FIX ──────────────────────────────────────────
        # Do NOT clear_current_face() here. acr_gate_bridge.py calls
        # /verify_gate_entry/{uid} for the same tap and needs the face state
        # to still be present to authorise the gate. If we clear it here,
        # the bridge sees "no face" and sends FAIL to the Arduino even though
        # the website already shows SUCCESS.
        # Instead, mark attendance as already logged so verify_gate_entry
        # skips the second attendance write.
        mark_attendance_logged()
        # ────────────────────────────────────────────────────────────────
        
        return {
            "status": "SUCCESS",
            "message": "Face and ID verified successfully",
            "user": {
                "full_name": recognized_user.full_name,
                "id_no": recognized_user.id_no,
                "role": recognized_user.role.value,
                "department": recognized_user.department.name if recognized_user.department else "Unknown",
                "image_path": recognized_user.image_path,
                "folder_name": recognized_user.folder_name
            },
            "attendance": {
                "action": status_message,
                "time": log_time,
                "date": today.strftime("%Y-%m-%d")
            },
            "id_verified": True
        }
    
    # If no ID was provided, just return face recognition result WITHOUT logging attendance
    print("✅ Face Recognized - Waiting for ID scan to complete verification")
    
    # Store the recognized face for RFID cross-verification (used by acr_gate_bridge.py)
    set_current_face(recognized_user.id_no, recognized_user.full_name)
    
    # NOTE: Don't reset anti-spoofing state here yet - waiting for ID verification
    # Will reset after full SUCCESS or if person walks away (timeout)
    
    return {
        "status": "SUCCESS",
        "message": "Face recognized - Please scan ID to confirm",
        "user": {
            "full_name": recognized_user.full_name,
            "id_no": recognized_user.id_no,
            "role": recognized_user.role.value,
            "department": recognized_user.department.name if recognized_user.department else "Unknown",
            "image_path": recognized_user.image_path,
            "folder_name": recognized_user.folder_name
        },
        "id_verified": False
    }

@app.post("/verify_json")
async def verify_entry_with_json_images(id_no: str = Form(...), image: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Verify entry and return response with images in JSON format
    Same as /verify endpoint but returns Base64 encoded images
    """
    print(f"\n--- JSON Verification Request Received ---")
    print(f"Scanned ID No: {id_no}")
    
    # Use the same verification logic as the original verify endpoint
    contents = await image.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Convert captured image to JSON format
    captured_image_json = ImageJSONConverter.numpy_array_to_json(frame)
    
    recognized_user = None
    try:
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = face_system.detector(frame, verbose=False, imgsz=320)
        
        if results and results[0].boxes.data.tolist():
            detections = results[0].boxes.data.tolist()
            detection = detections[0]
            x1, y1, x2, y2, confidence, _ = detection
            
            face_image = frame_pil.crop((int(x1), int(y1), int(x2), int(y2)))
            current_embedding = face_system.get_embedding(face_image)
            
            if current_embedding is not None:
                best_match_name, min_distance = None, float('inf')
                
                for name, known_embedding in face_system.known_face_embeddings.items():
                    dist = (current_embedding - known_embedding).norm().item()
                    if dist < min_distance:
                        min_distance, best_match_name = dist, name
                
                # FINAL BALANCED MATCHING: Optimized threshold
                if best_match_name and min_distance < 1.4:  # Balanced threshold
                    recognized_user = db.query(models.User).filter(models.User.folder_name == best_match_name).first()
                    
    except Exception as e:
        print(f"Face recognition error: {e}")
    
    scanned_user = db.query(models.User).filter(models.User.id_no == id_no).first()
    
    if not scanned_user:
        log_failed_scan(db, id_no, "ID Not Found", f"Scanned ID '{id_no}' does not exist in database")
        return {
            "status": "FAIL_ID_NOT_FOUND",
            "captured_image": captured_image_json,
            "timestamp": datetime.now().isoformat()
        }
    
    # Get user's image in JSON format
    user_image_json = None
    if scanned_user.image_path:
        image_file_path = f"database/{scanned_user.folder_name}/{scanned_user.folder_name}.jpg"
        if os.path.exists(image_file_path):
            user_image_json = ImageJSONConverter.image_file_to_json(image_file_path)
    
    faces_detected = False
    try:
        if results and results[0].boxes.data.tolist():
            faces_detected = True
    except:
        faces_detected = False
    
    if not faces_detected:
        # Note: Not logging as failed scan - no face detected is not a security issue
        return {
            "status": "FAIL_NO_FACE",
            "captured_image": captured_image_json,
            "scanned_user": {
                "full_name": scanned_user.full_name,
                "id_no": scanned_user.id_no,
                "role": scanned_user.role.value,
                "department": scanned_user.department.name if scanned_user.department else "Unknown",
                "image_path": scanned_user.image_path,
                "image_json": user_image_json
            },
            "timestamp": datetime.now().isoformat()
        }
    
    if not recognized_user:
        log_failed_scan(db, id_no, "Face Mismatch", f"Face mismatch - ID used ({id_no})")
        return {
            "status": "MISMATCH",
            "captured_image": captured_image_json,
            "scanned_user": {
                "full_name": scanned_user.full_name,
                "id_no": scanned_user.id_no,
                "role": scanned_user.role.value,
                "department": scanned_user.department.name if scanned_user.department else "Unknown",
                "image_path": scanned_user.image_path,
                "image_json": user_image_json
            },
            "timestamp": datetime.now().isoformat()
        }
    
    if scanned_user.id == recognized_user.id:
        # Successful verification - log attendance using parity-based rule so
        # only successful taps advance TIME IN → TIME OUT → TIME IN → ...
        current_time = datetime.now()
        today = date.today()
        status_message, log_time = record_successful_attendance(
            db, recognized_user.id, current_time
        )

        return {
            "status": "SUCCESS",
            "captured_image": captured_image_json,
            "user": {
                "full_name": recognized_user.full_name,
                "id_no": recognized_user.id_no,
                "role": recognized_user.role.value,
                "department": recognized_user.department.name if recognized_user.department else "Unknown",
                "image_path": recognized_user.image_path,
                "image_path": scanned_user.image_path,
                "image_json": user_image_json
            },
            "attendance": {
                "action": status_message,
                "time": log_time,
                "date": today.strftime("%Y-%m-%d")
            },
            "timestamp": datetime.now().isoformat()
        }
    else:
        log_failed_scan(db, id_no, "Face Mismatch", f"Face mismatch - ID used ({id_no})")
        return {
            "status": "MISMATCH",
            "captured_image": captured_image_json,
            "scanned_user": {
                "full_name": scanned_user.full_name,
                "id_no": scanned_user.id_no,
                "role": scanned_user.role.value,
                "department": scanned_user.department.name if scanned_user.department else "Unknown",
                "image_path": scanned_user.image_path,
                "image_json": user_image_json
            },
            "timestamp": datetime.now().isoformat()
        }

# --- Real-Time Recognition Logic (WebSocket) ---
def recognition_thread_worker(loop: asyncio.AbstractEventLoop, websocket: WebSocket, db: Session, distance_threshold: float):
    # This entire function for the dashboard's live view remains unchanged.
    # ...
    # (The existing correct WebSocket logic goes here)
    # ...
    asyncio.set_event_loop(loop)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("THREAD ERROR: Could not open video stream."); return
    print("THREAD INFO: Camera opened. Starting recognition loop.")
    
    last_scan_times = {}
    COOLDOWN_SECONDS = 2
    
    # Add 3-second delay before first scan
    print("THREAD INFO: Waiting 3 seconds before starting face recognition scanning...")
    delay_start = time.time()
    scanning_started = False
    
    while not shutdown_event.is_set() and websocket.client_state.name == 'CONNECTED':
        ret, frame = cap.read()
        if not ret: time.sleep(0.1); continue
        latest_scan_data = None
        
        # Check if we're still in the 3-second delay period
        if not scanning_started and time.time() - delay_start < 3:
            # During delay period: send stats but don't process faces.
            # Use the shared helper so total_exit / total_logs are always
            # present (partial payloads would briefly flash to 0 on the UI).
            payload = {"stats": compute_daily_stats(db), "latest_scan": None}
            if not shutdown_event.is_set():
                asyncio.run_coroutine_threadsafe(websocket.send_json(payload), loop)
            time.sleep(0.1)
            continue
        elif not scanning_started:
            print("THREAD INFO: Starting face recognition scanning now!")
            # Reset anti-spoofing state for new session
            face_system.reset_detection_state()
            print("🔄 Face recognition system reset for new session")
            scanning_started = True
            
        try:
            results = face_system.detector(frame, verbose=False, imgsz=320)
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            best_match_name, min_distance = None, float('inf')
            for detection in results[0].boxes.data.tolist():
                x1, y1, x2, y2, _, _ = detection
                
                # ANTI-SPOOFING: Check if this is a live face
                is_live, liveness_reason = face_system.detect_liveness(frame, (x1, y1, x2, y2))
                
                if not is_live:
                    print(f"🚫 LIVENESS CHECK FAILED: {liveness_reason}")
                    # NOTE: Don't log liveness failures during continuous scanning
                    # These are often false positives (lighting, motion, etc.)
                    continue  # Skip this detection and try next frame
                
                face_image = frame_pil.crop((int(x1), int(y1), int(x2), int(y2)))
                current_embedding = face_system.get_embedding(face_image)
                if current_embedding is not None:
                    for name, known_embedding in face_system.known_face_embeddings.items():
                        dist = (current_embedding - known_embedding).norm().item()
                        if dist < min_distance: min_distance, best_match_name = dist, name
            # FINAL BALANCED MATCHING: Use optimized threshold (1.4)
            if best_match_name and min_distance < 1.4:
                user = db.query(models.User).filter(models.User.folder_name == best_match_name).first()
                if user:
                    current_time = datetime.now()
                    last_scan = last_scan_times.get(user.id)
                    if not last_scan or (current_time - last_scan).total_seconds() > COOLDOWN_SECONDS:
                        last_scan_times[user.id] = current_time
                        # Parity-based TIME IN / TIME OUT — only successful taps alternate.
                        status_message, log_time = record_successful_attendance(db, user.id, current_time)
                        latest_scan_data = {"full_name": user.full_name, "id_no": user.id_no, "image_path": user.image_path, "role": user.role.value, "department": user.department.name if user.department else "Unknown", "status": status_message, "log_time": log_time}
            # Shared helper guarantees the full stat object (incl. total_exit
            # and total_logs) so the dashboard never flashes stale zeros.
            payload = {"stats": compute_daily_stats(db), "latest_scan": latest_scan_data}
            if not shutdown_event.is_set():
                asyncio.run_coroutine_threadsafe(websocket.send_json(payload), loop)
            time.sleep(0.1)
        except Exception as e:
            print(f"Error in recognition thread: {e}"); break
    cap.release()
    print("THREAD INFO: Shutdown signaled. Camera released, thread finishing.")

# --- WebSocket Endpoint ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, db: Session = Depends(get_db)):
    await websocket.accept()
    print("Client connected via WebSocket.")
    
    # Add to RFID connections for real-time updates
    rfid_websocket_connections.add(websocket)
    print(f"WebSocket connection added. Total connections: {len(rfid_websocket_connections)}")
    
    # Wait for messages from client
    try:
        while True:
            data = await websocket.receive_text()
            print(f"Received WebSocket message: {data}")
            
            if data == "START_RECOGNITION":
                print("Starting face recognition thread...")
                loop = asyncio.get_running_loop()
                shutdown_event.clear()
                try:
                    await loop.run_in_executor(None, recognition_thread_worker, loop, websocket, db, 1.2)
                except Exception as e:
                    print(f"Recognition thread error: {e}")
                break
            elif data == "STOP_RECOGNITION":
                print("Stopping face recognition...")
                shutdown_event.set()
                break
            elif data == "RFID_CLIENT_CONNECTED":
                print("RFID client connected successfully!")
                await websocket.send_text("RFID_CLIENT_ACK")
            elif data == "ping":
                # Respond to keepalive ping
                await websocket.send_text("pong")
            elif data == "pong":
                print("Received pong from client")
    except Exception as e:
        print(f"Websocket connection error: {e}")
    finally:
        print("Client disconnected. Cleaning up.")
        shutdown_event.set()
        rfid_websocket_connections.discard(websocket)
        print(f"WebSocket connection removed. Total connections: {len(rfid_websocket_connections)}")

# --- RFID Endpoints ---
# Global RFID scanner instance and WebSocket connections
rfid_scanner_instance = None
rfid_websocket_connections = set()
main_event_loop = None

@app.on_event("startup")
async def startup_event():
    """Capture the main event loop on startup"""
    global main_event_loop
    main_event_loop = asyncio.get_running_loop()
    print(f"Main event loop captured: {main_event_loop}")

@app.get("/rfid/status")
async def get_rfid_status():
    """Get RFID scanner status"""
    try:
        if rfid_scanner_instance and rfid_scanner_instance.is_scanning:
            status = rfid_scanner_instance.get_status()
            return {
                "status": "RFID scanner active",
                "active": True,
                "last_card_uid": status.get("last_card_uid"),
                "reader_connected": status.get("reader_connected")
            }
        else:
            return {"status": "RFID scanner not active", "active": False}
    except Exception as e:
        return {"error": str(e)}

@app.post("/rfid/start")
async def start_rfid_scanner():
    """Start RFID scanner"""
    global rfid_scanner_instance
    try:
        if rfid_scanner_instance and rfid_scanner_instance.is_scanning:
            return {"message": "RFID scanner already running", "success": True}
        
        # Create callback function to broadcast to WebSocket connections
        def on_card_detected(card_uid: str):
            # Broadcast to all WebSocket connections
            print(f"RFID card detected: {card_uid}. Broadcasting to {len(rfid_websocket_connections)} WebSocket connections.")
            
            # Use the stored main event loop to send WebSocket messages
            if main_event_loop and not main_event_loop.is_closed():
                for websocket in rfid_websocket_connections.copy():
                    try:
                        # Schedule the coroutine to run in the main event loop
                        asyncio.run_coroutine_threadsafe(
                            websocket.send_text(f"RFID_DETECTED:{card_uid}"), 
                            main_event_loop
                        )
                        print(f"Sent RFID_DETECTED:{card_uid} to WebSocket")
                    except Exception as e:
                        logger.error(f"Error sending RFID data to WebSocket: {e}")
                        rfid_websocket_connections.discard(websocket)
            else:
                print("Main event loop not available for WebSocket broadcast")
        
        # Create and start RFID scanner
        rfid_scanner_instance = RFIDScanner(on_card_detected=on_card_detected)
        if rfid_scanner_instance.start_scanning():
            return {"message": "RFID scanner started", "success": True}
        else:
            return {"error": "Failed to start RFID scanner", "success": False}
    except Exception as e:
        return {"error": str(e), "success": False}

@app.post("/rfid/stop")
async def stop_rfid_scanner():
    """Stop RFID scanner"""
    global rfid_scanner_instance
    try:
        if rfid_scanner_instance:
            rfid_scanner_instance.stop_scanning()
            rfid_scanner_instance = None
        return {"message": "RFID scanner stopped", "success": True}
    except Exception as e:
        return {"error": str(e), "success": False}

@app.get("/rfid/detect")
async def detect_rfid_card():
    """Direct RFID card detection endpoint"""
    global rfid_scanner_instance
    try:
        if rfid_scanner_instance and rfid_scanner_instance.is_scanning:
            # Try to read a card directly
            card_uid = rfid_scanner_instance.read_card_uid()
            if card_uid:
                return {
                    "card_detected": True,
                    "card_uid": card_uid,
                    "success": True
                }
            else:
                return {
                    "card_detected": False,
                    "success": True
                }
        else:
            return {"error": "RFID scanner not active", "success": False}
    except Exception as e:
        return {"error": str(e), "success": False}

@app.get("/users/by-rfid/{rfid_uid}")
async def get_user_by_rfid(rfid_uid: str, db: Session = Depends(get_db)):
    """
    Look up a card UID.

    Checks the AdminCard table FIRST so that tapping a registered
    security-guard card on the dashboard flow (which goes through this
    endpoint, not /verify_gate_entry) correctly activates Visitor
    Registration Mode instead of being reported as "Unauthorized".

    Returns one of:
      { success: true,  is_guard: true,  guard: {...} }   # admin / guard card
      { success: true,  user: {...} }                      # regular user
      { success: false, error: "User not found" }          # unknown UID
    """
    try:
        # ── Guard / admin card? ──────────────────────────────────────────────
        admin_card = db.query(models.AdminCard).filter(
            models.AdminCard.rfid_uid == rfid_uid,
            models.AdminCard.is_active == True
        ).first()
        if admin_card:
            print(f"👮 Guard card tapped on dashboard by {admin_card.guard_name} ({rfid_uid}) — entering Visitor Mode")
            activate_visitor_mode(admin_card.guard_name, rfid_uid)
            await broadcast_visitor_mode(
                active=True,
                guard_name=admin_card.guard_name,
                guard_rfid=rfid_uid,
            )
            return {
                "success": True,
                "is_guard": True,
                "action": "VISITOR_MODE",
                "guard": {
                    "guard_name": admin_card.guard_name,
                    "rfid_uid": rfid_uid,
                },
                # `user` is None so existing frontend checks that require a
                # user object still short-circuit cleanly — the `is_guard`
                # flag is the new, explicit signal.
                "user": None,
            }

        # ── Regular user ─────────────────────────────────────────────────────
        user = db.query(models.User).filter(models.User.rfid_uid == rfid_uid).first()

        if not user:
            return {"error": "User not found", "success": False}

        user_data = {
            "id_no": user.id_no,
            "full_name": user.full_name,
            "role": user.role.value,
            "department": user.department.name if user.department else "Unknown",
            "folder_name": user.folder_name,
            "image_path": user.image_path,
            "rfid_uid": user.rfid_uid
        }

        return {"user": user_data, "success": True}

    except Exception as e:
        return {"error": str(e), "success": False}

@app.get("/verify_gate_entry/{rfid_uid}")
async def verify_gate_entry(rfid_uid: str, db: Session = Depends(get_db)):
    """
    SECURE Gate Entry Verification:
    Checks that the RFID card matches the currently recognized face.
    Used by acr_gate_bridge.py to prevent ID/face mismatch.
    
    Flow:
    1. Face is recognized by camera → stored in backend state
    2. RFID card is tapped → this endpoint checks if face matches card
    3. Only opens gate if face + RFID match
    """
    try:
        # ── STEP 0: Check if this is a security-guard / admin card ───────────
        admin_card = db.query(models.AdminCard).filter(
            models.AdminCard.rfid_uid == rfid_uid,
            models.AdminCard.is_active == True
        ).first()
        if admin_card:
            print(f"👮 Admin card tapped by {admin_card.guard_name} ({rfid_uid}) — entering Visitor Mode")
            activate_visitor_mode(admin_card.guard_name, rfid_uid)
            await broadcast_visitor_mode(
                active=True,
                guard_name=admin_card.guard_name,
                guard_rfid=rfid_uid
            )
            return {
                "success": True,
                "action":  "VISITOR_MODE",
                "reason":  f"Admin card — Visitor Registration Mode activated by {admin_card.guard_name}",
                "guard": {
                    "guard_name": admin_card.guard_name,
                    "rfid_uid":   rfid_uid,
                }
            }
        # ─────────────────────────────────────────────────────────────────────

        # Step 1: Look up the RFID card user
        user = db.query(models.User).filter(models.User.rfid_uid == rfid_uid).first()
        
        if not user:
            print(f"❌ RFID card {rfid_uid} not registered in database")
            return {
                "success": False,
                "action": "DENY",
                "reason": "Card not registered",
                "user": None
            }
        
        user_data = {
            "id_no": user.id_no,
            "full_name": user.full_name,
            "role": user.role.value,
            "department": user.department.name if user.department else "Unknown",
            "folder_name": user.folder_name,
            "image_path": user.image_path,
            "rfid_uid": user.rfid_uid
        }
        
        # Step 2: Check if there's a currently recognized face
        current_face = get_current_face()
        
        if current_face is None:
            print(f"⚠️ No face recognized - cannot verify gate entry for {user.full_name}")
            # Broadcast deny to website so the card display updates
            await broadcast_scan_result(
                user_data,
                {"action": "FAILED", "time": datetime.now().strftime("%I:%M:%S %p"),
                 "failure_reason": "No face recognized"},
                db
            )
            return {
                "success": False,
                "action": "DENY",
                "reason": "No face recognized - please show your face to the camera first",
                "user": user_data
            }
        
        # Step 3: Compare face recognition with RFID card
        if current_face["id_no"] != user.id_no:
            print(f"🚫 MISMATCH! Face: {current_face['full_name']} ({current_face['id_no']}) vs Card: {user.full_name} ({user.id_no})")
            
            # Log the failed scan
            log_failed_scan(
                db, user.id_no, "Face Mismatch",
                f"Face recognized as {current_face['full_name']} but RFID card belongs to {user.full_name}"
            )
            
            # Clear the face state (prevent reuse after mismatch)
            clear_current_face()

            # Broadcast mismatch to website
            await broadcast_scan_result(
                user_data,
                {"action": "FAILED", "time": datetime.now().strftime("%I:%M:%S %p"),
                 "failure_reason": "Face and ID mismatch"},
                db
            )
            
            return {
                "success": False,
                "action": "DENY",
                "reason": f"Face mismatch - Face: {current_face['full_name']}, Card: {user.full_name}",
                "user": user_data,
                "face_user": {
                    "id_no": current_face["id_no"],
                    "full_name": current_face["full_name"]
                }
            }
        
        # Step 4: MATCH! Face and RFID belong to the same person
        print(f"✅ MATCH! Face + RFID verified for {user.full_name} ({user.id_no})")
        
        current_time = datetime.now()
        today = date.today()

        # ── RACE-CONDITION FIX ───────────────────────────────────────────────
        # /verify_face_first may have already logged attendance for this tap
        # (it runs concurrently with acr_gate_bridge.py's /verify_gate_entry call).
        # If it did, skip the second write; just open the gate and update website.
        if is_attendance_logged():
            print(f"⏩ Attendance already logged by /verify_face_first — skipping duplicate write for {user.full_name}")
            # Retrieve the most recent log to return correct status/time to the caller
            existing_log = db.query(models.AttendanceLog).filter(
                models.AttendanceLog.user_id == user.id,
                models.AttendanceLog.log_date == today
            ).order_by(models.AttendanceLog.time_in.desc()).first()
            if existing_log:
                # Each row is ONE tap event under the new schema.
                # Its action type is stored in log_type and its wall-clock
                # time lives in `time_in` (kept that name for compatibility).
                if existing_log.log_type == models.LogTypeEnum.time_out:
                    status_message = "TIME OUT"
                else:
                    status_message = "TIME IN"
                log_time = existing_log.time_in.strftime("%I:%M:%S %p")
            else:
                status_message = "TIME IN"
                log_time = current_time.strftime("%I:%M:%S %p")
        else:
            # Normal path — log attendance now using the parity rule.
            # (Only successful taps advance the TIME IN / TIME OUT sequence;
            # any failure branch above returns early and cannot get here.)
            status_message, log_time = record_successful_attendance(
                db, user.id, current_time
            )
            print(f"✅ {user.full_name} recorded {status_message} at {log_time}")
        # ─────────────────────────────────────────────────────────────────────
        
        attendance_data = {
            "action": status_message,
            "time": log_time,
            "date": today.strftime("%Y-%m-%d")
        }

        # Clear the face state (one-time use per verification)
        clear_current_face()

        # ── WEBSITE UPDATE ───────────────────────────────────────────────────
        # Broadcast the verified result to all WebSocket clients so the website
        # shows exactly the same outcome the Arduino received.
        await broadcast_scan_result(user_data, attendance_data, db)
        # ─────────────────────────────────────────────────────────────────────
        
        return {
            "success": True,
            "action": "ALLOW",
            "reason": "Face + RFID verified",
            "user": user_data,
            "attendance": attendance_data
        }
        
    except Exception as e:
        print(f"❌ Error in verify_gate_entry: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "action": "DENY",
            "reason": f"System error: {str(e)}",
            "user": None
        }

@app.get("/current_face_status")
async def current_face_status():
    """Check if a face is currently recognized (for debugging)"""
    face = get_current_face()
    if face:
        return {"has_face": True, "face": face}
    return {"has_face": False, "face": None}

@app.post("/verify_phone")
async def verify_phone(request: Request, db: Session = Depends(get_db)):
    """
    PHONE VERIFICATION: Standalone ID verification without face recognition.
    Used by the phone scanner in 'verify' mode to check if an ID exists
    and log attendance (TIME_IN/TIME_OUT) for the user.
    
    Request body:
        - rfid_uid: The ID number to verify
        - device_info: Optional device information
    
    Returns:
        - success: True if verified and attendance logged
        - user: User details if found
        - action: TIME_IN or TIME_OUT
        - time: Timestamp of the log
    """
    try:
        data = await request.json()
        rfid_uid = data.get('rfid_uid')
        device_info = data.get('device_info', 'Phone Verification')
        
        if not rfid_uid:
            return {"success": False, "error": "No ID provided"}
        
        # Look up user by RFID/ID
        user = db.query(models.User).filter(models.User.rfid_uid == rfid_uid).first()
        
        if not user:
            return {"success": False, "error": "User not found", "scanned_id": rfid_uid}
        
        # Log attendance (TIME_IN/TIME_OUT)
        status_message, log_time = record_successful_attendance(db, user.id)
        
        # Broadcast to WebSocket clients
        await broadcast_attendance_update({
            "type": "attendance_logged",
            "user_id": user.id,
            "user_name": user.full_name,
            "action": status_message,
            "time": log_time,
            "source": device_info
        })
        
        return {
            "success": True,
            "user": {
                "id": user.id,
                "full_name": user.full_name,
                "id_no": user.id_no,
                "department": user.department,
                "role": user.role,
                "rfid_uid": user.rfid_uid
            },
            "action": status_message,
            "time": log_time,
            "message": f"✓ {status_message}: {user.full_name}"
        }
        
    except Exception as e:
        print(f"❌ Error in verify_phone: {e}")
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}

# ═══════════════════════════════════════════════════════════════════════════
#  USER REGISTRATION SYSTEM - PHONE-BASED ID SCANNING
#  Replaces RFID hardware with phone QR/NFC scanning for new user registration
# ═══════════════════════════════════════════════════════════════════════════

# Registration session storage: session_id -> registration_data
registration_sessions: Dict[str, Dict] = {}
registration_lock = asyncio.Lock()
REGISTRATION_TIMEOUT_SECONDS = 60  # Sessions expire after 60 seconds

def generate_registration_session_id() -> str:
    """Generate unique session ID for user registration"""
    return f"REG_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"

def cleanup_expired_registration_sessions():
    """Remove expired registration sessions"""
    current_time = datetime.now()
    expired = []
    for session_id, session in registration_sessions.items():
        session_time = session.get('created_at')
        if session_time and (current_time - session_time).seconds > REGISTRATION_TIMEOUT_SECONDS:
            expired.append(session_id)
    for session_id in expired:
        del registration_sessions[session_id]
        print(f"🧹 Cleaned up expired registration session: {session_id}")

# Pydantic model for user registration request
from pydantic import BaseModel

class UserRegistrationRequest(BaseModel):
    full_name: str
    id_no: str
    department: str
    role: str

@app.post("/register/create-session")
async def create_registration_session(
    user_data: UserRegistrationRequest,
    db: Session = Depends(get_db)
):
    """
    STEP 1: Dashboard initiates user registration
    
    Creates a registration session with form data.
    Returns session_id and phone scanner URL.
    """
    print(f"\n📝 REGISTRATION STEP 1: Create session for new user")
    print(f"   Name: {user_data.full_name}")
    print(f"   ID: {user_data.id_no}")
    
    # Cleanup old sessions
    cleanup_expired_registration_sessions()
    
    # Check if ID number already exists
    existing_user = db.query(models.User).filter(models.User.id_no == user_data.id_no).first()
    if existing_user:
        return {
            "success": False,
            "error": "ID number already exists",
            "message": f"User with ID {user_data.id_no} is already registered"
        }
    
    # Create registration session
    session_id = generate_registration_session_id()
    
    async with registration_lock:
        registration_sessions[session_id] = {
            "session_id": session_id,
            "user_data": {
                "full_name": user_data.full_name,
                "id_no": user_data.id_no,
                "department": user_data.department,
                "role": user_data.role
            },
            "scanned_id": None,  # Will be filled by phone scan
            "status": "pending_scan",  # pending_scan, scanned, completed, expired
            "created_at": datetime.now(),
            "scanned_at": None
        }
    
    phone_url = f"http://192.168.1.7:8000/static/register_phone_scanner.html?session_id={session_id}"
    
    print(f"   ✓ Session created: {session_id}")
    print(f"   Phone URL: {phone_url}")
    
    return {
        "success": True,
        "session_id": session_id,
        "phone_scan_url": phone_url,
        "timeout_seconds": REGISTRATION_TIMEOUT_SECONDS,
        "message": "Registration session created. Please scan ID on phone within 60 seconds."
    }

@app.post("/register/scan-id")
async def register_scan_id(
    request: Request,
    session_id: str = Body(..., embed=True),
    scanned_data: str = Body(..., embed=True),  # QR code data or NFC UID
    device_info: str = Body(default="Phone Scanner", embed=True),
    db: Session = Depends(get_db)
):
    """
    STEP 2: Phone scans ID (QR code or NFC)
    
    The phone automatically sends scanned ID without showing it to user.
    This prevents manual ID injection.
    """
    print(f"\n📱 REGISTRATION STEP 2: Phone scanned ID")
    print(f"   Session: {session_id}")
    print(f"   Device: {device_info}")
    
    async with registration_lock:
        session = registration_sessions.get(session_id)
    
    if not session:
        print(f"⛔ ERROR: Session not found")
        return {
            "success": False,
            "error": "Invalid session",
            "message": "Session not found or expired. Please start registration again."
        }
    
    # Check session status
    if session["status"] != "pending_scan":
        print(f"⛔ ERROR: Session already processed (status: {session['status']})")
        return {
            "success": False,
            "error": "Session already processed",
            "message": "This registration session has already been used."
        }
    
    # Check timeout
    elapsed = (datetime.now() - session["created_at"]).seconds
    if elapsed > REGISTRATION_TIMEOUT_SECONDS:
        async with registration_lock:
            session["status"] = "expired"
        print(f"⛔ ERROR: Session expired ({elapsed}s > {REGISTRATION_TIMEOUT_SECONDS}s)")
        return {
            "success": False,
            "error": "Session expired",
            "message": f"Registration session expired after {REGISTRATION_TIMEOUT_SECONDS} seconds."
        }
    
    # Check if scanned ID is already registered to another user
    existing_with_id = db.query(models.User).filter(models.User.rfid_uid == scanned_data).first()
    if existing_with_id:
        print(f"⛔ ERROR: Scanned ID already assigned to {existing_with_id.full_name}")
        return {
            "success": False,
            "error": "ID already registered",
            "message": f"This ID is already assigned to {existing_with_id.full_name}"
        }
    
    # Store scanned ID
    async with registration_lock:
        session["scanned_id"] = scanned_data
        session["status"] = "scanned"
        session["scanned_at"] = datetime.now()
    
    print(f"   ✓ Scanned ID stored (hidden for security)")
    print(f"   Status: Ready for final registration")
    
    return {
        "success": True,
        "session_id": session_id,
        "status": "scanned",
        "message": "ID scanned successfully. Please complete registration on dashboard."
    }

@app.post("/register/complete")
async def complete_registration(
    session_id: str = Form(...),
    photo: UploadFile = File(None),
    db: Session = Depends(get_db)
):
    """
    STEP 3: Complete user registration with photo
    
    Creates user record with form data + scanned ID + photo.
    """
    print(f"\n✅ REGISTRATION STEP 3: Complete registration")
    print(f"   Session: {session_id}")
    
    async with registration_lock:
        session = registration_sessions.get(session_id)
    
    if not session:
        return {
            "success": False,
            "error": "Session not found",
            "message": "Invalid or expired session"
        }
    
    if session["status"] != "scanned":
        return {
            "success": False,
            "error": "ID not scanned",
            "message": "Please scan ID on phone before completing registration"
        }
    
    # Check timeout
    elapsed = (datetime.now() - session["created_at"]).seconds
    if elapsed > REGISTRATION_TIMEOUT_SECONDS:
        return {
            "success": False,
            "error": "Session expired",
            "message": "Registration session expired"
        }
    
    user_data = session["user_data"]
    scanned_id = session["scanned_id"]
    
    try:
        # Save photo if provided
        image_path = None
        if photo:
            # Create user folder
            folder_name = f"{user_data['id_no']}_{user_data['full_name'].replace(' ', '_')}"
            user_dir = os.path.join("database", folder_name)
            os.makedirs(user_dir, exist_ok=True)
            
            # Save photo
            filename = f"profile_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
            image_path = os.path.join(user_dir, filename)
            
            contents = await photo.read()
            with open(image_path, "wb") as f:
                f.write(contents)
            
            print(f"   Photo saved: {image_path}")
        
        # Get department
        dept = db.query(models.Department).filter(models.Department.name == user_data['department']).first()
        if not dept:
            # Create department if not exists
            dept = models.Department(name=user_data['department'])
            db.add(dept)
            db.commit()
            db.refresh(dept)
        
        # Create user
        new_user = models.User(
            full_name=user_data['full_name'],
            id_no=user_data['id_no'],
            department_id=dept.id,
            role=models.RoleEnum[user_data['role'].lower()],
            rfid_uid=scanned_id,  # The scanned ID becomes the RFID/Card UID
            folder_name=folder_name if photo else None,
            image_path=image_path.replace("\\", "/") if image_path else None,
            is_active=True
        )
        
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        
        # Mark session as completed
        async with registration_lock:
            session["status"] = "completed"
            session["user_id"] = new_user.id
        
        print(f"   ✓ User registered: {new_user.full_name} (ID: {new_user.id_no})")
        print(f"   ✓ Card UID: {scanned_id}")
        
        # Rebuild face database if photo was uploaded
        if image_path:
            print("   Rebuilding face database...")
            face_system.build_database('database')
        
        return {
            "success": True,
            "message": f"User {new_user.full_name} registered successfully!",
            "user": {
                "id": new_user.id,
                "full_name": new_user.full_name,
                "id_no": new_user.id_no,
                "rfid_uid": new_user.rfid_uid,
                "department": new_user.department.name,
                "role": new_user.role.value
            }
        }
        
    except Exception as e:
        db.rollback()
        print(f"❌ Registration error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": "Registration failed",
            "message": str(e)
        }

@app.get("/register/session/{session_id}")
async def get_registration_session_status(session_id: str):
    """Check registration session status (for polling)"""
    async with registration_lock:
        session = registration_sessions.get(session_id)
    
    if not session:
        return {"exists": False, "status": "not_found"}
    
    elapsed = (datetime.now() - session["created_at"]).seconds
    
    return {
        "exists": True,
        "status": session["status"],
        "user_data": session["user_data"],
        "has_scanned_id": session["scanned_id"] is not None,
        "elapsed_seconds": elapsed,
        "timeout_seconds": REGISTRATION_TIMEOUT_SECONDS,
        "expires_in": max(0, REGISTRATION_TIMEOUT_SECONDS - elapsed)
    }

@app.get("/register/active-sessions")
async def list_registration_sessions():
    """List all active registration sessions (admin/debug)"""
    cleanup_expired_registration_sessions()
    
    active = []
    async with registration_lock:
        for session_id, session in registration_sessions.items():
            if session["status"] in ["pending_scan", "scanned"]:
                active.append({
                    "session_id": session_id,
                    "user": session["user_data"]["full_name"],
                    "id_no": session["user_data"]["id_no"],
                    "status": session["status"],
                    "elapsed_seconds": (datetime.now() - session["created_at"]).seconds
                })
    
    return {
        "active_sessions": active,
        "count": len(active)
    }


# ═══════════════════════════════════════════════════════════════════════════
#  PERSISTENT PHONE INPUT SYSTEM - NO EXPIRATION
#  Always-ready phone page routes input to waiting dashboard
# ═══════════════════════════════════════════════════════════════════════════

# Dashboard waiting state: {dashboard_id: {status, received_id, timestamp}}
dashboard_waiters: Dict[str, Dict] = {}
waiter_lock = asyncio.Lock()

# Phone submission queue (for routing to dashboards)
phone_input_queue: List[Dict] = []
queue_lock = asyncio.Lock()

def generate_waiter_id() -> str:
    """Generate unique waiter ID for dashboard"""
    return f"WAIT_{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:4]}"

@app.post("/phone-waiter/start")
async def start_phone_waiter():
    """
    Dashboard clicks "Assign RFID Card" → starts waiting for phone input
    
    Returns a waiter_id that dashboard uses to poll for input.
    Phone page is always ready at fixed URL without any ID.
    """
    print(f"\n📡 DASHBOARD: Started waiting for phone input")
    
    waiter_id = generate_waiter_id()
    
    async with waiter_lock:
        dashboard_waiters[waiter_id] = {
            "waiter_id": waiter_id,
            "status": "waiting",  # waiting, received
            "received_id": None,
            "started_at": datetime.now(),
            "received_at": None
        }
    
    # Fixed URL - no session ID needed
    phone_url = "http://192.168.1.7:8000/static/dual_auth_phone.html?mode=register"
    
    print(f"   ✓ Waiter created: {waiter_id}")
    print(f"   📱 Phone URL: {phone_url}")
    
    return {
        "success": True,
        "waiter_id": waiter_id,
        "phone_url": phone_url,
        "message": "Ready to receive phone input"
    }

@app.post("/phone-waiter/submit")
async def submit_phone_input(
    scanned_id: str = Body(..., embed=True),
    device_info: str = Body(default="Phone", embed=True)
):
    """
    Phone submits ID (always available, no session needed)
    
    Backend finds a waiting dashboard and routes the ID to it.
    If no dashboard waiting, ID is queued for next dashboard.
    """
    scanned_id = scanned_id.upper().strip()
    print(f"\n📱 PHONE INPUT: Received ID {scanned_id}")
    
    # Find a waiting dashboard
    async with waiter_lock:
        waiting_dashboards = [
            (wid, w) for wid, w in dashboard_waiters.items()
            if w["status"] == "waiting"
        ]
    
    if waiting_dashboards:
        # Route to the first waiting dashboard (FIFO)
        waiter_id, waiter = waiting_dashboards[0]
        
        async with waiter_lock:
            waiter["received_id"] = scanned_id
            waiter["status"] = "received"
            waiter["received_at"] = datetime.now()
        
        print(f"   ✓ Routed to dashboard waiter: {waiter_id}")
        
        return {
            "success": True,
            "message": "ID sent to dashboard",
            "routed_to": waiter_id
        }
    else:
        # No dashboard waiting - queue the input
        async with queue_lock:
            phone_input_queue.append({
                "scanned_id": scanned_id,
                "submitted_at": datetime.now(),
                "device_info": device_info
            })
            # Keep only last 10 inputs
            if len(phone_input_queue) > 10:
                phone_input_queue.pop(0)
        
        print(f"   ⏳ No dashboard waiting - queued for next")
        
        return {
            "success": True,
            "message": "No dashboard waiting - ID queued",
            "queued": True
        }

@app.get("/phone-waiter/{waiter_id}")
async def get_waiter_status(waiter_id: str):
    """
    Dashboard polls for phone input
    
    Also checks if there's a queued input available.
    """
    async with waiter_lock:
        waiter = dashboard_waiters.get(waiter_id)
    
    if not waiter:
        return {
            "exists": False,
            "status": "not_found"
        }
    
    # If waiting and there's a queued input, assign it
    if waiter["status"] == "waiting":
        async with queue_lock:
            if phone_input_queue:
                queued = phone_input_queue.pop(0)
                waiter["received_id"] = queued["scanned_id"]
                waiter["status"] = "received"
                waiter["received_at"] = datetime.now()
                print(f"   ✓ Assigned queued ID to waiter: {waiter_id}")
    
    elapsed = (datetime.now() - waiter["started_at"]).seconds if waiter["started_at"] else 0
    
    return {
        "exists": True,
        "waiter_id": waiter_id,
        "status": waiter["status"],
        "received_id": waiter["received_id"],
        "elapsed_seconds": elapsed
    }

@app.post("/phone-waiter/cancel")
async def cancel_phone_waiter(waiter_id: str = Body(..., embed=True)):
    """Dashboard cancels waiting"""
    async with waiter_lock:
        if waiter_id in dashboard_waiters:
            del dashboard_waiters[waiter_id]
    
    return {"success": True, "message": "Waiter cancelled"}


# ═══════════════════════════════════════════════════════════════════════════
#  DUAL AUTHENTICATION SYSTEM - PHONE + LAPTOP
#  Session-based two-factor authentication for multi-user support
# ═══════════════════════════════════════════════════════════════════════════

# Thread-safe session storage for concurrent users
# session_id -> {uid, face_data, timestamp, status}
dual_auth_sessions: Dict[str, Dict] = {}
dual_auth_lock = asyncio.Lock()

SESSION_TIMEOUT_SECONDS = 60  # Sessions expire after 60 seconds

def generate_session_id() -> str:
    """Generate unique session ID for each authentication attempt"""
    return f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"

def cleanup_expired_sessions():
    """Remove expired sessions to prevent memory leaks"""
    current_time = datetime.now()
    expired = []
    for session_id, session in dual_auth_sessions.items():
        session_time = session.get('timestamp')
        if session_time and (current_time - session_time).seconds > SESSION_TIMEOUT_SECONDS:
            expired.append(session_id)
    for session_id in expired:
        del dual_auth_sessions[session_id]
        print(f"🧹 Cleaned up expired session: {session_id}")

@app.post("/dual-auth/scan-id")
async def scan_id(
    rfid_uid: str = Body(..., embed=True),
    device_info: str = Body(default="Phone Scanner", embed=True),
    db: Session = Depends(get_db)
):
    """
    STEP 1: Phone scans ID (RFID/QR/NFC simulation)
    
    Creates a new authentication session with the UID.
    Returns session_id that must be used for face verification.
    """
    rfid_uid = rfid_uid.upper().strip()
    
    print(f"\n📱 DUAL-AUTH STEP 1: ID scanned from {device_info}")
    print(f"   UID: {rfid_uid}")
    
    # Cleanup old sessions periodically
    cleanup_expired_sessions()
    
    # Verify UID exists in database
    user = db.query(models.User).filter(models.User.rfid_uid == rfid_uid).first()
    
    if not user:
        print(f"⛔ DENIED: Card {rfid_uid} not registered")
        return {
            "success": False,
            "error": "Card not registered",
            "message": f"RFID card {rfid_uid} is not registered in the system",
            "session_id": None
        }
    
    # Create new session
    session_id = generate_session_id()
    
    async with dual_auth_lock:
        dual_auth_sessions[session_id] = {
            "rfid_uid": rfid_uid,
            "user_id": user.id,
            "id_no": user.id_no,
            "full_name": user.full_name,
            "face_data": None,  # Will be filled in step 2
            "timestamp": datetime.now(),
            "status": "pending_face",  # pending_face, verified, denied, expired
            "device_info": device_info
        }
    
    print(f"   ✓ Session created: {session_id}")
    print(f"   User: {user.full_name} ({user.id_no})")
    print(f"   Status: Waiting for face scan...")
    
    return {
        "success": True,
        "session_id": session_id,
        "user": {
            "id_no": user.id_no,
            "full_name": user.full_name,
            "rfid_uid": user.rfid_uid,
            "department": user.department.name if user.department else "Unknown",
            "role": user.role.value
        },
        "message": "ID verified. Please scan face within 60 seconds.",
        "timeout_seconds": SESSION_TIMEOUT_SECONDS
    }

@app.post("/dual-auth/scan-face")
async def scan_face(
    session_id: str = Body(..., embed=True),
    face_image: UploadFile = File(...),
    device_info: str = Body(default="Laptop Camera", embed=True),
    db: Session = Depends(get_db)
):
    """
    STEP 2: Laptop scans face and associates with session
    
    Performs face recognition and stores result in session.
    Triggers final verification automatically.
    """
    print(f"\n💻 DUAL-AUTH STEP 2: Face scan from {device_info}")
    print(f"   Session: {session_id}")
    
    async with dual_auth_lock:
        session = dual_auth_sessions.get(session_id)
    
    if not session:
        print(f"⛔ ERROR: Session not found or expired")
        return {
            "success": False,
            "access": "DENIED",
            "error": "Session not found",
            "message": "Invalid or expired session. Please scan ID again."
        }
    
    if session.get("status") != "pending_face":
        print(f"⛔ ERROR: Session already processed")
        return {
            "success": False,
            "access": "DENIED", 
            "error": "Session already processed",
            "message": "This session has already been verified."
        }
    
    # Check timeout
    elapsed = (datetime.now() - session["timestamp"]).seconds
    if elapsed > SESSION_TIMEOUT_SECONDS:
        async with dual_auth_lock:
            session["status"] = "expired"
        print(f"⛔ ERROR: Session expired ({elapsed}s > {SESSION_TIMEOUT_SECONDS}s)")
        return {
            "success": False,
            "access": "DENIED",
            "error": "Session expired",
            "message": f"Session expired after {SESSION_TIMEOUT_SECONDS} seconds. Please scan ID again."
        }
    
    # Perform face recognition
    try:
        image_bytes = await face_image.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise ValueError("Invalid image data")
        
        # Use existing face recognition system
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_system.recognize_faces(rgb_frame)
        
        if not results:
            print(f"⛔ DENIED: No face detected")
            async with dual_auth_lock:
                session["status"] = "no_face"
            
            # Log failed attempt
            log_failed_scan(db, session["id_no"], "No Face Detected",
                           f"Dual-auth: No face detected for session {session_id}")
            
            return {
                "success": False,
                "access": "DENIED",
                "error": "No face detected",
                "message": "No face detected in image. Please try again."
            }
        
        # Get best match
        best_match = max(results, key=lambda x: x.get("confidence", 0))
        recognized_name = best_match.get("name", "Unknown")
        confidence = best_match.get("confidence", 0)
        
        print(f"   Face recognized: {recognized_name} (confidence: {confidence:.2f})")
        
        # Extract ID from recognized name (format: "folder_name - full_name")
        recognized_id_no = None
        recognized_full_name = recognized_name
        
        if " - " in recognized_name:
            parts = recognized_name.split(" - ", 1)
            recognized_id_no = parts[0].strip()
            recognized_full_name = parts[1].strip()
        
        # Store face data in session
        async with dual_auth_lock:
            session["face_data"] = {
                "id_no": recognized_id_no,
                "full_name": recognized_full_name,
                "confidence": confidence,
                "all_matches": results
            }
        
        # STEP 3: Auto-verify the dual authentication
        return await verify_dual_auth_internal(session_id, db)
        
    except Exception as e:
        print(f"❌ Error in face recognition: {e}")
        import traceback
        traceback.print_exc()
        
        async with dual_auth_lock:
            session["status"] = "error"
        
        return {
            "success": False,
            "access": "DENIED",
            "error": "Face recognition failed",
            "message": str(e)
        }

async def verify_dual_auth_internal(session_id: str, db: Session):
    """
    STEP 3: Internal verification - compares ID and Face
    Called automatically after face scan
    """
    print(f"\n🔐 DUAL-AUTH STEP 3: Verifying ID + Face match")
    
    async with dual_auth_lock:
        session = dual_auth_sessions.get(session_id)
    
    if not session:
        return {
            "success": False,
            "access": "DENIED",
            "error": "Session lost"
        }
    
    id_no_from_card = session["id_no"]
    id_no_from_face = session["face_data"]["id_no"] if session["face_data"] else None
    
    print(f"   Card ID: {id_no_from_card}")
    print(f"   Face ID: {id_no_from_face}")
    
    # Compare IDs
    if id_no_from_face and id_no_from_face == id_no_from_card:
        # MATCH! Grant access
        print(f"✅ MATCH! Dual authentication successful")
        
        user = db.query(models.User).filter(models.User.id_no == id_no_from_card).first()
        
        # Log attendance
        current_time = datetime.now()
        today = date.today()
        
        if is_attendance_logged():
            # Check existing log
            existing_log = db.query(models.AttendanceLog).filter(
                models.AttendanceLog.user_id == user.id,
                models.AttendanceLog.log_date == today
            ).order_by(models.AttendanceLog.time_in.desc()).first()
            
            if existing_log and existing_log.log_type == models.LogTypeEnum.time_out:
                status_message = "TIME OUT"
            else:
                status_message = "TIME IN"
            log_time = existing_log.time_in.strftime("%I:%M:%S %p") if existing_log else current_time.strftime("%I:%M:%S %p")
        else:
            status_message, log_time = record_successful_attendance(db, user.id, current_time)
        
        attendance_data = {
            "action": status_message,
            "time": log_time,
            "date": today.strftime("%Y-%m-%d")
        }
        
        user_data = {
            "id_no": user.id_no,
            "full_name": user.full_name,
            "role": user.role.value,
            "department": user.department.name if user.department else "Unknown",
            "rfid_uid": user.rfid_uid
        }
        
        # Mark session as verified
        async with dual_auth_lock:
            session["status"] = "verified"
            session["result"] = {
                "access": "GRANTED",
                "user": user_data,
                "attendance": attendance_data
            }
        
        # Broadcast to dashboard
        await broadcast_scan_result(user_data, attendance_data, db)
        
        print(f"   ✓ Access GRANTED - {status_message}")
        
        return {
            "success": True,
            "access": "GRANTED",
            "gate_action": "OPEN",
            "session_id": session_id,
            "user": user_data,
            "attendance": attendance_data,
            "message": f"Welcome {user.full_name}! Dual authentication successful.",
            "auth_method": "dual-auth (Phone ID + Laptop Face)"
        }
    
    else:
        # MISMATCH - Deny access
        print(f"⛔ DENIED: Face and ID do not match!")
        
        async with dual_auth_lock:
            session["status"] = "denied"
        
        # Log failed scan
        log_failed_scan(db, id_no_from_card, "Dual-Auth Mismatch",
                       f"Card: {id_no_from_card}, Face recognized: {id_no_from_face or 'Unknown'}")
        
        # Broadcast failure to dashboard
        await broadcast_scan_result(
            {"id_no": id_no_from_card, "full_name": session["full_name"], "rfid_uid": session["rfid_uid"]},
            {"action": "FAILED", "time": datetime.now().strftime("%I:%M:%S %p"),
             "failure_reason": f"Face mismatch - Card: {id_no_from_card}, Face: {id_no_from_face or 'Unknown'}"},
            db
        )
        
        return {
            "success": False,
            "access": "DENIED",
            "gate_action": "CLOSE",
            "session_id": session_id,
            "error": "Face and ID mismatch",
            "message": f"Face does not match the ID card. Card: {id_no_from_card}, Face recognized: {id_no_from_face or 'Unknown'}",
            "details": {
                "card_id": id_no_from_card,
                "face_id": id_no_from_face
            }
        }

@app.get("/dual-auth/session/{session_id}")
async def get_session_status(session_id: str):
    """Check the status of a dual-auth session (for polling)"""
    async with dual_auth_lock:
        session = dual_auth_sessions.get(session_id)
    
    if not session:
        return {"exists": False, "status": "not_found"}
    
    return {
        "exists": True,
        "status": session["status"],
        "user": {
            "id_no": session["id_no"],
            "full_name": session["full_name"]
        },
        "elapsed_seconds": (datetime.now() - session["timestamp"]).seconds,
        "timeout_seconds": SESSION_TIMEOUT_SECONDS
    }

@app.get("/dual-auth/active-sessions")
async def list_active_sessions():
    """List all active dual-auth sessions (for debugging/monitoring)"""
    cleanup_expired_sessions()
    
    active = []
    async with dual_auth_lock:
        for session_id, session in dual_auth_sessions.items():
            if session["status"] == "pending_face":
                active.append({
                    "session_id": session_id,
                    "user": session["full_name"],
                    "id_no": session["id_no"],
                    "elapsed_seconds": (datetime.now() - session["timestamp"]).seconds
                })
    
    return {
        "active_sessions": active,
        "count": len(active)
    }

# ═══════════════════════════════════════════════════════════════════════════
#  RFID PHONE SIMULATOR - TEMPORARY TEST MODE
#  This endpoint simulates RFID hardware using phone/web input
#  Can be replaced with real RFID hardware later without changing backend logic
# ═══════════════════════════════════════════════════════════════════════════

@app.post("/simulate_rfid_scan")
async def simulate_rfid_scan(
    request: Request,
    rfid_uid: str = Body(..., embed=True),
    device_info: str = Body(default="Phone Simulator", embed=True),
    db: Session = Depends(get_db)
):
    """
    Phone-based RFID Simulation Endpoint
    
    Accepts RFID UID from phone/web simulator and performs full verification:
    1. Checks if face is currently recognized
    2. Verifies UID exists in database
    3. Matches face with UID owner
    4. Logs attendance if successful
    5. Broadcasts result to dashboard via WebSocket
    
    Returns:
        - ACCESS GRANTED: Face + UID match → Gate opens
        - ACCESS DENIED: Face missing, UID unknown, or mismatch
    """
    rfid_uid = rfid_uid.upper().strip()
    
    print(f"\n📱 PHONE SIMULATION: RFID scan received")
    print(f"   UID: {rfid_uid}")
    print(f"   Device: {device_info}")
    
    # ── STEP 1: Check for currently recognized face ─────────────────────────
    current_face = get_current_face()
    
    if current_face is None:
        print(f"⛔ DENIED: No face recognized before card scan")
        return {
            "success": False,
            "access": "DENIED",
            "gate_action": "CLOSE",
            "reason": "No face recognized - please show your face to the camera first",
            "user": None,
            "attendance": None
        }
    
    print(f"   Face recognized: {current_face['full_name']} ({current_face['id_no']})")
    
    # ── STEP 2: Look up RFID card in database ────────────────────────────────
    user = db.query(models.User).filter(models.User.rfid_uid == rfid_uid).first()
    
    if not user:
        print(f"⛔ DENIED: RFID card {rfid_uid} not registered")
        # Log failed scan
        log_failed_scan(db, rfid_uid, "Card Not Registered", 
                       f"Phone simulation - Card {rfid_uid} not in database")
        
        # Broadcast to website
        await broadcast_scan_result(
            {"id_no": "Unknown", "full_name": "Unknown Card", "rfid_uid": rfid_uid},
            {"action": "FAILED", "time": datetime.now().strftime("%I:%M:%S %p"),
             "failure_reason": "Card not registered"},
            db
        )
        
        return {
            "success": False,
            "access": "DENIED",
            "gate_action": "CLOSE",
            "reason": f"RFID card {rfid_uid} is not registered in the system",
            "user": None,
            "attendance": None
        }
    
    print(f"   Card owner: {user.full_name} ({user.id_no})")
    
    # ── STEP 3: Verify face matches RFID owner ─────────────────────────────
    if current_face["id_no"] != user.id_no:
        print(f"⛔ DENIED: Face mismatch!")
        print(f"   Face: {current_face['full_name']} ({current_face['id_no']})")
        print(f"   Card: {user.full_name} ({user.id_no})")
        
        # Log failed scan
        log_failed_scan(db, user.id_no, "Face Mismatch",
                       f"Face {current_face['full_name']} but card belongs to {user.full_name}")
        
        user_data = {
            "id_no": user.id_no,
            "full_name": user.full_name,
            "role": user.role.value,
            "department": user.department.name if user.department else "Unknown",
            "folder_name": user.folder_name,
            "image_path": user.image_path,
            "rfid_uid": user.rfid_uid
        }
        
        # Broadcast mismatch to website
        await broadcast_scan_result(
            user_data,
            {"action": "FAILED", "time": datetime.now().strftime("%I:%M:%S %p"),
             "failure_reason": f"Face mismatch - Face: {current_face['full_name']}"},
            db
        )
        
        # Clear face state (prevent reuse)
        clear_current_face()
        
        return {
            "success": False,
            "access": "DENIED",
            "gate_action": "CLOSE",
            "reason": f"Face does not match card owner. Face: {current_face['full_name']}, Card: {user.full_name}",
            "user": user_data,
            "face_user": current_face,
            "attendance": None
        }
    
    # ── STEP 4: MATCH! Grant access ────────────────────────────────────────
    print(f"✅ GRANTED: Face + RFID verified for {user.full_name}")
    
    current_time = datetime.now()
    today = date.today()
    
    # Log attendance
    if is_attendance_logged():
        # Attendance already logged by another path
        print(f"   Attendance already logged")
        existing_log = db.query(models.AttendanceLog).filter(
            models.AttendanceLog.user_id == user.id,
            models.AttendanceLog.log_date == today
        ).order_by(models.AttendanceLog.time_in.desc()).first()
        
        if existing_log and existing_log.log_type == models.LogTypeEnum.time_out:
            status_message = "TIME OUT"
        else:
            status_message = "TIME IN"
        log_time = existing_log.time_in.strftime("%I:%M:%S %p") if existing_log else current_time.strftime("%I:%M:%S %p")
    else:
        # Log attendance now
        status_message, log_time = record_successful_attendance(db, user.id, current_time)
        print(f"   Attendance: {status_message} at {log_time}")
    
    attendance_data = {
        "action": status_message,
        "time": log_time,
        "date": today.strftime("%Y-%m-%d")
    }
    
    user_data = {
        "id_no": user.id_no,
        "full_name": user.full_name,
        "role": user.role.value,
        "department": user.department.name if user.department else "Unknown",
        "folder_name": user.folder_name,
        "image_path": user.image_path,
        "rfid_uid": user.rfid_uid
    }
    
    # Broadcast success to website
    await broadcast_scan_result(user_data, attendance_data, db)
    
    # Clear face state
    clear_current_face()
    
    # Return success response
    return {
        "success": True,
        "access": "GRANTED",
        "gate_action": "OPEN",
        "reason": f"Welcome {user.full_name}! Face + RFID verified successfully.",
        "user": user_data,
        "attendance": attendance_data,
        "simulation_note": f"Test mode via {device_info} - replace with real RFID hardware later"
    }


# ═══════════════════════════════════════════════════════════════════════════
#  ADMIN / SECURITY GUARD CARD MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════

@app.post("/admin-cards/register")
async def register_admin_card(
    rfid_uid: str = Form(...),
    guard_name: str = Form(...),
    db: Session = Depends(get_db)
):
    """Register an RFID card as a security-guard / admin card for visitor mode."""
    existing = db.query(models.AdminCard).filter(models.AdminCard.rfid_uid == rfid_uid).first()
    if existing:
        existing.guard_name = guard_name
        existing.is_active  = True
        db.commit()
        return {"success": True, "message": f"Admin card updated for {guard_name}", "card": {
            "rfid_uid": existing.rfid_uid, "guard_name": existing.guard_name
        }}
    card = models.AdminCard(rfid_uid=rfid_uid, guard_name=guard_name)
    db.add(card)
    db.commit()
    db.refresh(card)
    print(f"👮 Admin card registered: {guard_name} ({rfid_uid})")
    return {"success": True, "message": f"Admin card registered for {guard_name}", "card": {
        "rfid_uid": card.rfid_uid, "guard_name": card.guard_name
    }}


@app.get("/admin-cards")
async def list_admin_cards(db: Session = Depends(get_db)):
    """List all registered admin / security-guard cards."""
    cards = db.query(models.AdminCard).filter(models.AdminCard.is_active == True).all()
    return {"success": True, "cards": [
        {"id": c.id, "rfid_uid": c.rfid_uid, "guard_name": c.guard_name,
         "created_at": c.created_at.isoformat()}
        for c in cards
    ]}


@app.delete("/admin-cards/{rfid_uid}")
async def remove_admin_card(rfid_uid: str, db: Session = Depends(get_db)):
    """Deactivate an admin card."""
    card = db.query(models.AdminCard).filter(models.AdminCard.rfid_uid == rfid_uid).first()
    if not card:
        raise HTTPException(status_code=404, detail="Admin card not found")
    card.is_active = False
    db.commit()
    return {"success": True, "message": f"Admin card {rfid_uid} deactivated"}


# ═══════════════════════════════════════════════════════════════════════════
#  VISITOR REGISTRATION
# ═══════════════════════════════════════════════════════════════════════════

@app.post("/visitors/register")
async def register_visitor(
    image: UploadFile = File(...),
    guard_rfid: str  = Form(None),
    purpose: str     = Form(None),
    notes: str       = Form(None),
    db: Session = Depends(get_db)
):
    """
    Register a visitor: save their face screenshot and log the record.
    Called by the frontend camera when Visitor Mode is active.
    """
    today = date.today()

    # Resolve guard info
    guard_name = visitor_mode_state.get("guard_name") or "Security Guard"
    guard_rfid = guard_rfid or visitor_mode_state.get("guard_rfid")

    # Count today's visitors for the visitor number
    visitor_count = db.query(models.Visitor).filter(
        models.Visitor.visit_date == today
    ).count() + 1

    # Save the face image
    contents = await image.read()
    visitors_dir = os.path.join("static", "images", "visitors")
    os.makedirs(visitors_dir, exist_ok=True)
    filename     = f"visitor_{today.strftime('%Y%m%d')}_{visitor_count:04d}.jpg"
    image_path   = os.path.join(visitors_dir, filename)
    with open(image_path, "wb") as f:
        f.write(contents)

    # Create visitor record
    visit_dt = datetime.now()
    visitor = models.Visitor(
        visit_datetime      = visit_dt,
        visit_date          = today,
        face_image_path     = image_path.replace("\\", "/"),
        registered_by_guard = guard_name,
        registered_by_rfid  = guard_rfid,
        purpose             = purpose,
        notes               = notes,
    )
    db.add(visitor)
    db.commit()
    db.refresh(visitor)

    print(f"👤 Visitor #{visitor_count} registered by {guard_name} at {visit_dt.strftime('%H:%M:%S')}")

    # Deactivate visitor mode after successful registration
    deactivate_visitor_mode()
    await broadcast_visitor_mode(active=False)

    # Broadcast visitor result to website queue
    visitor_scan = {
        "full_name":    f"Visitor #{visitor_count}",
        "id_no":        "VISITOR",
        "department":   f"Guest — registered by {guard_name}",
        "image_path":   f"/{image_path.replace(chr(92), '/')}",
        "role":         "visitor",
        "status":       "VISITOR",
        "log_time":     visit_dt.strftime("%I:%M:%S %p"),
        "failure_reason": None,
    }
    # Shared stats helper (includes total_exit / total_logs).
    payload = {
        "stats": compute_daily_stats(db, today),
        "latest_scan": visitor_scan,
    }
    for ws in rfid_websocket_connections.copy():
        try:
            await ws.send_json(payload)
        except Exception:
            rfid_websocket_connections.discard(ws)

    return {
        "success":        True,
        "visitor_number": visitor_count,
        "visitor_id":     visitor.id,
        "image_path":     f"/{image_path.replace(chr(92), '/')}",
        "visit_time":     visit_dt.isoformat(),
        "guard_name":     guard_name,
    }


@app.get("/visitors")
async def list_visitors(db: Session = Depends(get_db)):
    """List all visitor records, newest first."""
    visitors = db.query(models.Visitor).order_by(models.Visitor.visit_datetime.desc()).limit(200).all()
    return {"success": True, "visitors": [
        {"id": v.id,
         "visit_datetime": v.visit_datetime.isoformat(),
         "face_image_path": f"/{v.face_image_path}" if v.face_image_path else None,
         "registered_by_guard": v.registered_by_guard,
         "purpose": v.purpose}
        for v in visitors
    ]}


@app.get("/visitors/today")
async def list_visitors_today(db: Session = Depends(get_db)):
    """List today's visitor records."""
    today    = date.today()
    visitors = db.query(models.Visitor).filter(
        models.Visitor.visit_date == today
    ).order_by(models.Visitor.visit_datetime.desc()).all()
    return {"success": True, "count": len(visitors), "visitors": [
        {"id": v.id,
         "visit_datetime": v.visit_datetime.strftime("%I:%M:%S %p"),
         "face_image_path": f"/{v.face_image_path}" if v.face_image_path else None,
         "registered_by_guard": v.registered_by_guard,
         "purpose": v.purpose}
        for v in visitors
    ]}


@app.post("/rebuild_face_database")
async def rebuild_face_database():
    """
    Manual endpoint to force rebuild the face recognition database
    Useful for debugging and ensuring all users are properly loaded
    """
    try:
        print("\n" + "="*60)
        print("MANUAL FACE DATABASE REBUILD REQUESTED")
        print("="*60)
        
        face_system.build_database('database')
        
        # Show what was loaded
        print("\nLoaded Face Embeddings:")
        for name in face_system.known_face_embeddings.keys():
            print(f"  ✓ {name}")
        
        print("="*60 + "\n")
        
        return {
            "success": True,
            "message": "Face database rebuilt successfully",
            "users_loaded": list(face_system.known_face_embeddings.keys()),
            "total_users": len(face_system.known_face_embeddings)
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/register_user")
async def register_user(
    full_name: str = Form(...),
    id_no: str = Form(...),
    department: str = Form(...),
    role: str = Form(...),
    rfid_uid: str = Form(...),
    image: UploadFile = File(None),
    db: Session = Depends(get_db),
):
    """
    Register a new user and assign an RFID card UID.
    Now supports image upload for face recognition.
    """
    try:
        # CRITICAL FIX: Strip whitespace from all inputs to prevent mismatch issues
        full_name = full_name.strip()
        id_no = id_no.strip()
        department = department.strip()
        rfid_uid = rfid_uid.strip()
        
        # Check duplicate full_name, id_no, or RFID
        if db.query(models.User).filter(models.User.full_name == full_name).first():
            return {"success": False, "error": "User with this name is already registered"}
        if db.query(models.User).filter(models.User.id_no == id_no).first():
            return {"success": False, "error": "Duplicate ID number"}
        if db.query(models.User).filter(models.User.rfid_uid == rfid_uid).first():
            return {"success": False, "error": "RFID UID already assigned"}
        # Try to find department or create
        dept_obj = db.query(models.Department).filter(models.Department.name == department).first()
        if not dept_obj:
            dept_obj = models.Department(name=department)
            db.add(dept_obj)
            db.commit()
        # Create user folder and save image
        # CRITICAL FIX: Use only the full_name for folder (same as old users)
        # This ensures build_database() can match the folder name to the database full_name
        folder_name = full_name  # Don't add ID - keep it simple like existing users
        os.makedirs(f"database/{folder_name}", exist_ok=True)
        
        # Save user image if provided
        image_path = ""
        static_image_path = ""
        if image and image.filename:
            # Save image as "Full Name.jpg" (not using underscores - match old format)
            image_filename = f"{full_name}.jpg"
            
            # Read the uploaded image
            content = await image.read()
            
            # Save full image to static folder for display
            static_image_path = f"static/images/{image_filename}"
            os.makedirs("static/images", exist_ok=True)
            with open(static_image_path, "wb") as buffer:
                buffer.write(content)
            
            # CRITICAL FIX: Only crop for NEW users with full-body photos
            # Check if image needs cropping (full-body vs face-only)
            db_image_path = f"database/{folder_name}/{image_filename}"
            try:
                from PIL import Image
                import io
                pil_image = Image.open(io.BytesIO(content)).convert('RGB')
                
                # Use YOLO to detect face
                results = face_system.detector(pil_image, imgsz=640, verbose=False)
                
                if len(results[0].boxes) > 0:
                    # Get the first (largest) face
                    detection = results[0].boxes.data[0]
                    x1, y1, x2, y2 = map(int, detection[:4])
                    
                    # Calculate face/image ratio to determine if cropping is needed
                    face_width = x2 - x1
                    face_height = y2 - y1
                    face_area = face_width * face_height
                    image_area = pil_image.width * pil_image.height
                    face_ratio = face_area / image_area
                    
                    print(f"📊 Face occupies {face_ratio:.1%} of image")
                    
                    # Only crop if face is small (< 40% of image = full-body photo)
                    if face_ratio < 0.40:
                        # Add 30% padding around face
                        width, height = pil_image.size
                        padding_x = int((x2 - x1) * 0.3)
                        padding_y = int((y2 - y1) * 0.3)
                        
                        x1 = max(0, x1 - padding_x)
                        y1 = max(0, y1 - padding_y)
                        x2 = min(width, x2 + padding_x)
                        y2 = min(height, y2 + padding_y)
                        
                        # Crop the face region
                        face_crop = pil_image.crop((x1, y1, x2, y2))
                        face_crop.save(db_image_path, 'JPEG', quality=95)
                        print(f"✅ Full-body photo detected - cropped face for better recognition")
                    else:
                        # Face already prominent - save as is
                        with open(db_image_path, "wb") as buffer:
                            buffer.write(content)
                        print(f"✅ Face-only photo detected - saved as is (no cropping needed)")
                else:
                    # No face detected - save full image
                    with open(db_image_path, "wb") as buffer:
                        buffer.write(content)
                    print(f"⚠️ No face detected - saved full image: {db_image_path}")
            except Exception as crop_error:
                # If cropping fails, save full image
                print(f"⚠️ Face cropping failed: {crop_error}. Saving full image.")
                with open(db_image_path, "wb") as buffer:
                    buffer.write(content)
            
            # Store the static path for frontend access (with leading slash)
            image_path = f"/static/images/{image_filename}"
        
        # Create user
        user = models.User(
            full_name=full_name,
            id_no=id_no,
            department_id=dept_obj.id,
            role=models.RoleEnum(role),
            folder_name=folder_name,
            image_path=image_path,
            rfid_uid=rfid_uid,
        )
        db.add(user)
        db.commit()
        
        # Rebuild face recognition database to include new user
        print(f"\n{'='*60}")
        print(f"🔄 REBUILDING FACE DATABASE FOR NEW USER: {full_name}")
        print(f"{'='*60}")
        face_system.build_database('database')
        print(f"\n✅ Face database rebuild complete!")
        print(f"📊 Total users now in system: {len(face_system.known_face_embeddings)}")
        print(f"👥 Users loaded: {list(face_system.known_face_embeddings.keys())}")
        print(f"{'='*60}\n")
        
        return {"success": True, "user": {
            "full_name": user.full_name,
            "id_no": user.id_no,
            "department": department,
            "role": role,
            "rfid_uid": rfid_uid,
            "image_path": image_path,
        }}
    except Exception as e:
        db.rollback()
        return {"success": False, "error": str(e)}

@app.delete("/delete_user/{user_id}")
async def delete_user(user_id: str, db: Session = Depends(get_db)):
    """
    Delete a user and all their associated data (photos, attendance logs, etc.)
    user_id can be: id_no, full_name, or rfid_uid
    """
    try:
        # Find user by ID number, name, or RFID
        user = None
        if user_id.isdigit() and len(user_id) >= 10:
            user = db.query(models.User).filter(models.User.id_no == user_id).first()
        else:
            user = db.query(models.User).filter(models.User.full_name == user_id).first()
            if not user:
                user = db.query(models.User).filter(models.User.rfid_uid == user_id).first()
        
        if not user:
            return {"success": False, "error": f"User not found: {user_id}"}
        
        user_name = user.full_name
        user_folder = user.folder_name
        user_image = user.image_path
        
        logger.info(f"🗑️ Deleting user: {user_name}")
        
        # 1. Delete attendance logs
        attendance_count = db.query(models.AttendanceLog).filter(
            models.AttendanceLog.user_id == user.id
        ).count()
        if attendance_count > 0:
            db.query(models.AttendanceLog).filter(
                models.AttendanceLog.user_id == user.id
            ).delete()
            logger.info(f"   ✅ Deleted {attendance_count} attendance log(s)")
        
        # 2. Delete failed scans
        failed_count = db.query(models.FailedScan).filter(
            models.FailedScan.scanned_id == user.id_no
        ).count()
        if failed_count > 0:
            db.query(models.FailedScan).filter(
                models.FailedScan.scanned_id == user.id_no
            ).delete()
            logger.info(f"   ✅ Deleted {failed_count} failed scan(s)")
        
        # 3. Delete user from database
        db.delete(user)
        db.commit()
        logger.info(f"   ✅ Deleted user from database")
        
        # 4. Delete physical files
        import shutil
        
        # Delete folder in database/
        folder_path = f"database/{user_folder}"
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
            logger.info(f"   ✅ Deleted folder: {folder_path}")
        
        # Delete image in static/images/
        if user_image:
            image_file = user_image.lstrip('/')
            if os.path.exists(image_file):
                os.remove(image_file)
                logger.info(f"   ✅ Deleted image: {image_file}")
        
        # 5. Rebuild face database
        logger.info(f"🔄 Rebuilding face database...")
        face_system.build_database('database')
        logger.info(f"✅ Face database rebuilt")
        
        return {
            "success": True,
            "message": f"User '{user_name}' deleted successfully",
            "deleted": {
                "user": user_name,
                "attendance_logs": attendance_count,
                "failed_scans": failed_count
            }
        }
        
    except Exception as e:
        logger.error(f"❌ Error deleting user: {e}")
        db.rollback()
        return {"success": False, "error": str(e)}

@app.get("/sync_file_system")
async def sync_file_system(db: Session = Depends(get_db)):
    """
    Sync file system with database:
    - Delete orphaned folders (folders without database entry)
    - Report missing folders (database entries without folders)
    """
    try:
        import shutil
        
        # Get all users from database
        db_users = db.query(models.User).all()
        db_folders = {user.folder_name for user in db_users}
        
        # Get all folders from file system
        database_path = "database"
        if not os.path.exists(database_path):
            return {"success": False, "error": "Database folder not found"}
        
        fs_folders = set()
        for item in os.listdir(database_path):
            item_path = os.path.join(database_path, item)
            if os.path.isdir(item_path):
                fs_folders.add(item)
        
        # Find orphaned folders (in file system but not in database)
        orphaned_folders = fs_folders - db_folders
        
        # Find missing folders (in database but not in file system)
        missing_folders = db_folders - fs_folders
        
        deleted_folders = []
        
        # Delete orphaned folders
        for folder in orphaned_folders:
            folder_path = os.path.join(database_path, folder)
            try:
                shutil.rmtree(folder_path)
                deleted_folders.append(folder)
                logger.info(f"🗑️ Deleted orphaned folder: {folder}")
            except Exception as e:
                logger.error(f"❌ Failed to delete {folder}: {e}")
        
        # Rebuild face database after cleanup
        if deleted_folders:
            logger.info("🔄 Rebuilding face database after cleanup...")
            face_system.build_database('database')
            logger.info("✅ Face database rebuilt")
        
        return {
            "success": True,
            "orphaned_folders_deleted": deleted_folders,
            "missing_folders": list(missing_folders),
            "summary": {
                "database_users": len(db_users),
                "file_system_folders": len(fs_folders),
                "orphaned_deleted": len(deleted_folders),
                "missing_folders": len(missing_folders)
            }
        }
        
    except Exception as e:
        logger.error(f"❌ Error syncing file system: {e}")
        return {"success": False, "error": str(e)}