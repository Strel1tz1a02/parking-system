# db.py  (MySQL 版)
import mysql.connector
from mysql.connector import Error
from datetime import datetime

MYSQL = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "parking_user",
    "password": "123456",
    "database": "parking_db",
    "autocommit": False,
}

def get_conn():
    return mysql.connector.connect(**MYSQL)

def now_dt():
    return datetime.now()

def init_db():
    conn = get_conn()
    cur = conn.cursor()

    # 建表（允许你没提前执行 SQL 时也能自动建）
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users(
      id INT AUTO_INCREMENT PRIMARY KEY,
      username VARCHAR(64) UNIQUE NOT NULL,
      password VARCHAR(128) NOT NULL,
      role ENUM('user','admin') NOT NULL,
      plate VARCHAR(32) NULL
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS vehicles(
      id INT AUTO_INCREMENT PRIMARY KEY,
      plate VARCHAR(32) UNIQUE NOT NULL,
      owner VARCHAR(64) NULL,
      phone VARCHAR(32) NULL
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS parking_records(
      id INT AUTO_INCREMENT PRIMARY KEY,
      plate VARCHAR(32) NOT NULL,
      entry_time DATETIME NOT NULL,
      exit_time DATETIME NULL,
      fee DECIMAL(10,2) NOT NULL DEFAULT 0.00,
      INDEX idx_plate(plate),
      INDEX idx_entry(entry_time)
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS user_plates(
      id INT AUTO_INCREMENT PRIMARY KEY,
      user_id INT NOT NULL,
      plate VARCHAR(32) NOT NULL,
      UNIQUE KEY uq_user_plate(user_id, plate),
      INDEX idx_user(user_id),
      CONSTRAINT fk_userplates_user FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """)

    # 默认管理员
    cur.execute("SELECT COUNT(*) FROM users WHERE role='admin'")
    (cnt,) = cur.fetchone()
    if cnt == 0:
        cur.execute(
            "INSERT INTO users(username,password,role,plate) VALUES(%s,%s,%s,%s)",
            ("admin", "123456", "admin", None),
        )

    conn.commit()
    cur.close()
    conn.close()

def auth_user(username, password):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, username, role, COALESCE(plate,'') FROM users WHERE username=%s AND password=%s",
        (username, password),
    )
    row = cur.fetchone()
    cur.close()
    conn.close()

    if not row:
        return None

    uid, uname, role, legacy_plate = row

    plates = user_get_plates(uid)
    if not plates and legacy_plate:
        plates = [legacy_plate]
        user_set_plates(uid, plates)

    return (uid, uname, role, plates)  # 第4个字段变为 list[str]


def user_get_plates(user_id: int):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT plate FROM user_plates WHERE user_id=%s ORDER BY plate", (user_id,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [r[0] for r in rows]

def user_set_plates(user_id: int, plates):
    # plates: list[str]
    plates = [p for p in plates if p]  # 去空
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM user_plates WHERE user_id=%s", (user_id,))
    for p in plates:
        cur.execute("INSERT IGNORE INTO user_plates(user_id, plate) VALUES(%s,%s)", (user_id, p))
    conn.commit()
    cur.close()
    conn.close()

def query_records(plate=None, t_from=None, t_to=None):
    conn = get_conn()
    cur = conn.cursor()

    sql = "SELECT id, plate, entry_time, exit_time, fee FROM parking_records WHERE 1=1"
    params = []

    if plate:
        sql += " AND plate=%s"
        params.append(plate)

    if t_from:
        # t_from/t_to 允许传字符串 'YYYY-MM-DD HH:MM:SS'
        sql += " AND entry_time >= %s"
        params.append(t_from)

    if t_to:
        sql += " AND entry_time <= %s"
        params.append(t_to)

    sql += " ORDER BY id DESC"
    cur.execute(sql, params)
    rows = cur.fetchall()

    cur.close()
    conn.close()
    return rows

def insert_entry(plate):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO parking_records(plate, entry_time) VALUES(%s, %s)",
        (plate, now_dt()),
    )
    conn.commit()
    cur.close()
    conn.close()

def get_open_record(plate):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, plate, entry_time FROM parking_records
        WHERE plate=%s AND exit_time IS NULL
        ORDER BY id DESC LIMIT 1
        """,
        (plate,),
    )
    row = cur.fetchone()
    cur.close()
    conn.close()
    return row  # (id, plate, entry_time) or None

def close_exit(record_id, exit_time, fee):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "UPDATE parking_records SET exit_time=%s, fee=%s WHERE id=%s",
        (exit_time, fee, record_id),
    )
    conn.commit()
    cur.close()
    conn.close()

def record_del(record_id: int):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM parking_records WHERE id=%s", (record_id,))
    conn.commit()
    cur.close()
    conn.close()

# ===== 用户管理 =====
def user_add(username, password, role, plates=None):
    plates = plates or []
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users(username,password,role,plate) VALUES(%s,%s,%s,%s)",
        (username, password, role, None),
    )
    user_id = cur.lastrowid
    conn.commit()
    cur.close()
    conn.close()

    user_set_plates(user_id, plates)


def user_del(user_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE id=%s", (user_id,))
    conn.commit()
    cur.close()
    conn.close()

def user_update(user_id, password=None, role=None, plates=None):
    fields = []
    params = []

    if password is not None:
        fields.append("password=%s")
        params.append(password)
    if role is not None:
        fields.append("role=%s")
        params.append(role)

    if not fields:
        return

    params.append(user_id)

    conn = get_conn()
    cur = conn.cursor()
    cur.execute(f"UPDATE users SET {', '.join(fields)} WHERE id=%s", params)
    conn.commit()
    cur.close()
    conn.close()
    if plates is not None:
        user_set_plates(user_id, plates)


def user_list():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    SELECT u.id, u.username, u.role,
        COALESCE(GROUP_CONCAT(up.plate ORDER BY up.plate SEPARATOR ','),'') AS plates
    FROM users u
    LEFT JOIN user_plates up ON up.user_id = u.id
    GROUP BY u.id, u.username, u.role
    ORDER BY u.id DESC
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

# ===== 车辆管理 =====
def vehicle_add(plate, owner="", phone=""):
    conn = get_conn()
    cur = conn.cursor()
    # MySQL: INSERT ... ON DUPLICATE KEY UPDATE
    cur.execute(
        """
        INSERT INTO vehicles(plate, owner, phone) VALUES(%s,%s,%s)
        ON DUPLICATE KEY UPDATE owner=VALUES(owner), phone=VALUES(phone)
        """,
        (plate, owner, phone),
    )
    conn.commit()
    cur.close()
    conn.close()

def vehicle_del(plate):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM vehicles WHERE plate=%s", (plate,))
    conn.commit()
    cur.close()
    conn.close()

def vehicle_update(plate, owner="", phone=""):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "UPDATE vehicles SET owner=%s, phone=%s WHERE plate=%s",
        (owner, phone, plate),
    )
    conn.commit()
    cur.close()
    conn.close()

def vehicle_list():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT plate, COALESCE(owner,''), COALESCE(phone,'') FROM vehicles ORDER BY plate ASC")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows
