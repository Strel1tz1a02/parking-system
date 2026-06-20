# app.py
import os
import cv2
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from datetime import datetime
from openpyxl import Workbook
from PIL import Image, ImageTk
import db
from pricing import calc_fee
from lpr_model import load_model, PlateRecognizer
from collections import defaultdict
def to_datetime(x):
    if x is None:
        return None
    if isinstance(x, datetime):
        return x
    if isinstance(x, str):
        return datetime.strptime(x, "%Y-%m-%d %H:%M:%S") #  将字符串格式转换为datetime对象
    raise TypeError(f"Unsupported time type: {type(x)}")

def get_now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def only_allow_0_9_A_F(s: str) -> str:
    # 只保留 0-9 和 A-F
    allowed = set("0123456789ABCDEF")
    s = (s or "").upper()
    return "".join([c for c in s if c in allowed])

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("停车场车辆管理系统")
        self.geometry("1100x650")
        self.resizable(True, True)

        db.init_db()

        self.model, self.idx2label, self.device = load_model("output.pth", "idx2label.json")
        self.pr = PlateRecognizer(self.model, self.idx2label, self.device)

        self._build_login()

    def _clear(self):
        for w in self.winfo_children():
            w.destroy()

    # ================= 登录 =================
    def _build_login(self):
        self._clear()

        frm = ttk.Frame(self, padding=20)
        frm.place(relx=0.5, rely=0.5, anchor="center")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        ttk.Label(frm, text="系统登录", font=("微软雅黑", 18, "bold")).grid(row=0, column=0, columnspan=2, pady=10)

        ttk.Label(frm, text="用户名：").grid(row=1, column=0, sticky="e", pady=8)
        ttk.Label(frm, text="密码：").grid(row=2, column=0, sticky="e", pady=8)

        self.e_user = ttk.Entry(frm, width=26)
        self.e_pwd = ttk.Entry(frm, width=26, show="*")
        self.e_user.grid(row=1, column=1,sticky="ew")
        self.e_pwd.grid(row=2, column=1, sticky="ew")

        ttk.Button(frm, text="登录", command=self._on_login).grid(row=3, column=0, columnspan=2, pady=12)

        ttk.Label(frm, text="默认管理员：admin / 123456", foreground="#666").grid(row=4, column=0, columnspan=2)

    def _on_login(self):
        u = self.e_user.get().strip()
        p = self.e_pwd.get().strip()
        row = db.auth_user(u, p)
        if not row:
            self.fail_login_count += 1
            messagebox.showerror("登录失败", f"用户名或密码错误（{self.fail_login_count}/3）")
            if self.fail_login_count >= 3:
                self.destroy()
            return

        self.fail_login_count = 0
        self.user = row
        _, _, role, _ = row
        if role == "admin":
            self._build_admin()
        else:
            self._build_user()

    # ================= 普通用户界面 =================
    def _build_user(self):
        self._clear()

        uid, uname, role, plates = self.user

        # 兼容：如果第4个字段还是单个字符串（旧结构），也能跑
        if isinstance(plates, str):
            plates = [plates] if plates else []
        else:
            plates = list(plates or [])

        # 未绑定任何车牌：直接拦截
        if not plates:
            messagebox.showwarning("提示", "您尚未绑定车牌，请联系管理员绑定后再使用。")
            self._build_login()
            return

        top = ttk.Frame(self, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text=f"普通用户：{uname}", font=("微软雅黑", 13, "bold")).pack(side="left")
        ttk.Button(top, text="退出登录", command=self._build_login).pack(side="right")

        frm = ttk.Frame(self, padding=10)
        frm.pack(fill="both", expand=True)

        # 条件
        cond = ttk.LabelFrame(frm, text="条件查询", padding=10)
        cond.pack(fill="x")

        # --- 第1行：车牌 + 查询按钮（确保按钮永远可见）
        r1 = ttk.Frame(cond)
        r1.pack(fill="x", pady=4)

        ttk.Label(r1, text="车牌照：").pack(side="left")
        self.u_plate = ttk.Combobox(r1, width=16, values=plates, state="readonly")
        self.u_plate.pack(side="left", padx=6)
        self.u_plate.current(0)

        ttk.Button(r1, text="查询", command=self._user_query).pack(side="right")

        # --- 第2行：时间范围
        r2 = ttk.Frame(cond)
        r2.pack(fill="x", pady=4)

        ttk.Label(r2, text="开始时间(YYYY-MM-DD HH:MM:SS)：").pack(side="left")
        self.u_from = ttk.Entry(r2, width=24)
        self.u_from.pack(side="left", padx=6)

        ttk.Label(r2, text="结束时间(YYYY-MM-DD HH:MM:SS)：").pack(side="left")
        self.u_to = ttk.Entry(r2, width=24)
        self.u_to.pack(side="left", padx=6)

        # 表格
        cols = ("id", "plate", "entry", "exit", "fee")
        # 表格（加滚动条）
        table_frame = ttk.Frame(frm)
        table_frame.pack(fill="both", expand=True, pady=10)

        self.tree_u = ttk.Treeview(table_frame, columns=cols, show="headings")

        for c, t, w in [
            ("id", "序号", 60),
            ("plate", "车牌照", 120),
            ("entry", "入库时间", 200),
            ("exit", "出库时间", 200),
            ("fee", "费用(元)", 100),
        ]:
            self.tree_u.heading(c, text=t)
            self.tree_u.column(c, width=w, anchor="center", stretch=True)

        ysb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree_u.yview)
        xsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree_u.xview)
        self.tree_u.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)

        self.tree_u.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")

        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        self._user_query()

    def _user_query(self):
        uid, uname, role, plates = self.user

        if not plates:
            messagebox.showwarning("提示", "您尚未绑定车牌，请联系管理员绑定。")
            return

        sel = self.u_plate.get().strip()
        if sel not in plates:
            messagebox.showerror("错误", "非法车牌选择")
            return

        plate = only_allow_0_9_A_F(sel)
        t_from = self.u_from.get().strip() or None
        t_to = self.u_to.get().strip() or None

        rows = db.query_records(plate=plate, t_from=t_from, t_to=t_to)

        for i in self.tree_u.get_children():
            self.tree_u.delete(i)
        for r in rows:
            self.tree_u.insert("", "end", values=r)

    # ================= 管理员界面 =================
    def _build_admin(self):
        self._clear()

        top = ttk.Frame(self, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="系统管理员", font=("微软雅黑", 13, "bold")).pack(side="left")
        ttk.Button(top, text="退出登录", command=self._build_login).pack(side="right")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)

        tab_gate = ttk.Frame(nb, padding=10)
        # tab_test = ttk.Frame(nb, padding=10)
        tab_report = ttk.Frame(nb, padding=10)
        tab_users = ttk.Frame(nb, padding=10)
        tab_veh = ttk.Frame(nb, padding=10)

        nb.add(tab_gate, text="出入口管理")
        # nb.add(tab_test, text="识别率测试(10张)")
        nb.add(tab_report, text="月报导出")
        nb.add(tab_users, text="用户管理")
        nb.add(tab_veh, text="车辆管理")

        self._admin_gate_ui(tab_gate)
        # self._admin_test_ui(tab_test)
        self._admin_report_ui(tab_report)
        self._admin_users_ui(tab_users)
        self._admin_vehicle_ui(tab_veh)

    # ---- 出入口：一次识别=入场；若该车未出场记录存在则判定为出场 ----
    def _admin_gate_ui(self, parent):
        left = ttk.Frame(parent)
        left.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(parent)
        right.pack(side="right", fill="y")

        self.lbl_cam = ttk.Label(left, text="摄像头窗口：按“抓拍识别”获取一次车牌", font=("微软雅黑", 10))
        self.lbl_cam.pack(anchor="w")

        self.canvas = tk.Label(left)
        self.canvas.pack(pady=6)

        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=6)
        ttk.Button(btns, text="打开摄像头", command=self._cam_open).pack(side="left", padx=4)
        ttk.Button(btns, text="抓拍识别(入/出场)", command=self._cam_capture_once).pack(side="left", padx=4)
        ttk.Button(btns, text="关闭摄像头", command=self._cam_close).pack(side="left", padx=4)

        self.cam = None
        self.last_frame = None
        self.cam_running = False 

        self.auto_lpr = True
        self._last_lpr_ts = 0.0          # 上次“尝试识别”时间（节流）
        self._last_event_plate = ""       # 上次“成功入/出场处理”的车牌
        self._last_event_ts = 0.0         # 上次事件时间（防重复触发）

        # 右侧显示信息
        ttk.Label(right, text="本次识别：", font=("微软雅黑", 10, "bold")).pack(anchor="w")
        self.var_plate = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.var_plate, foreground="green", font=("Consolas", 18, "bold")).pack(anchor="w", pady=6)

        self.var_msg = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.var_msg, foreground="#333").pack(anchor="w", pady=4)

        ttk.Separator(parent).pack(fill="x", pady=10)

        cols = ("id", "plate", "entry", "exit", "fee")
        # ===== 记录表（加滚动条，避免列被挤没）=====
        table_frame = ttk.Frame(parent)
        table_frame.pack(fill="both", expand=True, pady=6)

        cols = ("id", "plate", "entry", "exit", "fee")
        self.tree_a = ttk.Treeview(table_frame, columns=cols, show="headings", height=10)

        for c, t, w in [
            ("id", "序号", 60),
            ("plate", "车牌照", 120),
            ("entry", "入库时间", 170),
            ("exit", "出库时间", 170),
            ("fee", "费用(元)", 90),
        ]:
            self.tree_a.heading(c, text=t)
            self.tree_a.column(c, width=w, anchor="center", stretch=True)

        # 垂直滚动条
        ysb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree_a.yview)
        self.tree_a.configure(yscrollcommand=ysb.set)

        # 水平滚动条（关键：出库时间/费用看不到就是因为缺这个）
        xsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree_a.xview)
        self.tree_a.configure(xscrollcommand=xsb.set)

        self.tree_a.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")

        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        bar2 = ttk.Frame(parent)
        bar2.pack(fill="x", pady=4)

        ttk.Button(bar2, text="刷新记录", command=self._refresh_admin_records).pack(side="left", padx=4)
        ttk.Button(bar2, text="删除选中记录(按ID)", command=self._admin_del_record_selected).pack(side="left", padx=4)

        self._refresh_admin_records()

    def _refresh_admin_records(self):
        rows = db.query_records()
        for i in self.tree_a.get_children():
            self.tree_a.delete(i)
        for r in rows[:50]:
            self.tree_a.insert("", "end", values=r)

    def _admin_del_record_selected(self):
        sel = self.tree_a.selection()
        if not sel:
            messagebox.showwarning("提示", "请先在表格中选中一条记录")
            return

        vals = self.tree_a.item(sel[0])["values"]
        if not vals:
            messagebox.showwarning("提示", "未读取到选中行数据")
            return

        rid = int(vals[0])  # 第一列就是 parking_records.id（序号）

        if not messagebox.askyesno("确认删除", f"确定删除该条出入场记录吗？\n记录ID={rid}"):
            return

        db.record_del(rid)
        self._refresh_admin_records()
        self.var_msg.set(f"已删除记录 ID={rid}")

    def _cam_open(self):
        if self.cam is None:
            self.cam = cv2.VideoCapture(0)
        if not self.cam.isOpened():
            messagebox.showerror("错误", "摄像头打开失败")
            self.cam = None
            return
        self.cam_running = True   
        self._cam_loop()

    def _cam_loop(self):
        if not self.cam_running or self.cam is None:
            return

        ok, frame = self.cam.read()
        if ok:
            self.last_frame = frame.copy()
        res = self.pr.process_frame(frame)

        # 画稳定车牌框（绿色）
        if res["plate_crop_box"]:
            x0, y0, x1, y1 = res["plate_crop_box"]
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)

            show = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            show = cv2.resize(show, (640, 360))
            im = Image.fromarray(show)
            itk = ImageTk.PhotoImage(im)
            self.canvas.configure(image=itk)
            self.canvas.image = itk
            self._auto_recognize_and_handle(frame)

        self.after(30, self._cam_loop)

    def _auto_recognize_and_handle(self, frame):
        if not getattr(self, "auto_lpr", False):
            return

        now = time.time()

        # 1) 识别节流：每 0.8 秒最多识别一次（可调）
        if now - self._last_lpr_ts < 0.8:
            return
        self._last_lpr_ts = now

        res = self.pr.process_frame(frame)
        plate = only_allow_0_9_A_F(res["text"])

        # 2) 过滤：识别后不是 6 或 7 位，忽略本次捕获
        if len(plate) not in (6, 7):
            return

        # 3) 防止同一车牌在镜头里连续触发（冷却 5 秒，可调）
        if plate == self._last_event_plate and (now - self._last_event_ts) < 5.0:
            return

        self._last_event_plate = plate
        self._last_event_ts = now

        self._handle_plate_event(plate)

    def _cam_capture_once(self):
        if self.last_frame is None:
            messagebox.showwarning("提示", "请先打开摄像头")
            return

        res = self.pr.process_frame(self.last_frame)
        plate = only_allow_0_9_A_F(res["text"])

        if len(plate) not in (6, 7):
            self.var_plate.set("忽略")
            self.var_msg.set("识别结果不是6或7位，已忽略")
            return

        self._handle_plate_event(plate)

        open_row = db.get_open_record(plate)
        if open_row is None:
            db.insert_entry(plate)
            self.var_msg.set(f"入场：{plate}  时间：{get_now_str()}")
        else:
            rid, _, entry_time = open_row
            exit_time = get_now_str()
            fee = calc_fee(entry_time, exit_time)
            db.close_exit(rid, exit_time, fee)
            self.var_msg.set(f"出场：{plate}  入场：{entry_time}  出场：{exit_time}  费用：{fee:.2f}元")

        self._refresh_admin_records()

    def _handle_plate_event(self, plate: str):
        # 入/出场逻辑（从原 _cam_capture_once 里抽出来）
        self.var_plate.set(plate)

        open_row = db.get_open_record(plate)
        if open_row is None:
            db.insert_entry(plate)
            self.var_msg.set(f"入场：{plate}  时间：{get_now_str()}")
        else:
            rid, _, entry_time = open_row
            exit_time = get_now_str()
            fee = calc_fee(entry_time, exit_time)
            db.close_exit(rid, exit_time, fee)
            self.var_msg.set(f"出场：{plate}  入场：{entry_time}  出场：{exit_time}  费用：{fee:.2f}元")

        self._refresh_admin_records()

    def _cam_close(self):
        # 1. 停止循环
        self.cam_running = False

        # 2. 释放摄像头
        if self.cam is not None:
            self.cam.release()
            self.cam = None

        # 3. 清空画面
        self.last_frame = None
        self.canvas.configure(image="")
        self.canvas.image = None

    def _do_test_10(self):
        folder = filedialog.askdirectory(title="选择包含10张车牌图片的文件夹")
        if not folder:
            return

        exts = (".jpg", ".jpeg", ".png", ".bmp")
        files = [f for f in os.listdir(folder) if f.lower().endswith(exts)]
        files.sort()

        if len(files) < 10:
            messagebox.showwarning("提示", f"文件夹内图片不足10张（当前{len(files)}张）")
            return

        for i in self.tree_t.get_children():
            self.tree_t.delete(i)

        total = 0
        ok = 0

        for fn in files[:10]:
            path = os.path.join(folder, fn)
            img = cv2.imread(path)
            if img is None:
                continue

            # 真值从文件名提取：GT_XXXX.*
            gt = fn.split("_")[0].upper()
            gt = only_allow_0_9_A_F(gt)

            res = self.pr.process_frame(img)
            pred = only_allow_0_9_A_F(res["text"])

            total += 1
            good = (gt == pred)
            ok += 1 if good else 0

            self.tree_t.insert("", "end", values=(fn, gt, pred, "√" if good else "×"))

        acc = (ok / total * 100.0) if total else 0.0
        self.var_acc.set(f"识别率：{acc:.2f}%  （{ok}/{total}）")

    # ---- 月报：按月导出电子表格：序号、车牌、在场时间、总费用 + 本月总入库数/总收入 ----
    def _admin_report_ui(self, parent):
        frm = ttk.Frame(parent)
        frm.pack(fill="x", pady=8)

        ttk.Label(frm, text="月份(YYYY-MM)：").pack(side="left")
        self.e_month = ttk.Entry(frm, width=12)
        self.e_month.pack(side="left", padx=6)
        self.e_month.insert(0, datetime.now().strftime("%Y-%m"))

        ttk.Button(frm, text="导出Excel月报", command=self._export_month_report).pack(side="left", padx=6)

        self.var_report = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.var_report, foreground="green").pack(anchor="w", pady=6)

    def _export_month_report(self):
        month = self.e_month.get().strip()
        if len(month) != 7 or month[4] != "-":
            messagebox.showerror("错误", "月份格式应为 YYYY-MM")
            return

        y, m = map(int, month.split("-"))
        start_dt = datetime(y, m, 1)

        if m == 12:
            end_dt = datetime(y + 1, 1, 1)
        else:
            end_dt = datetime(y, m + 1, 1)

        start = start_dt.strftime("%Y-%m-%d %H:%M:%S")
        end = end_dt.strftime("%Y-%m-%d %H:%M:%S")


        rows = db.query_records(t_from=start, t_to=end)

        wb = Workbook()
        ws = wb.active
        ws.title = f"{month}月报"

        ws.append(["序号", "车牌照", "总在场时间(小时)", "总费用(元)"])

        agg = defaultdict(lambda: [0.0, 0.0])  # plate -> [hours_sum, fee_sum]

        total_income = 0.0
        total_records = 0  # 本月已出库记录数（你原来的 total_cars）

        for (_id, plate, entry, exit_, fee) in rows:
            if not exit_:
                continue  # 只统计已出库
            t1 = to_datetime(entry)
            t2 = to_datetime(exit_)
            hours = (t2 - t1).total_seconds() / 3600.0

            agg[plate][0] += hours
            agg[plate][1] += float(fee)

            total_income += float(fee)
            total_records += 1

        idx = 1
        for plate in sorted(agg.keys()):
            hours_sum, fee_sum = agg[plate]
            ws.append([idx, plate, round(hours_sum, 2), round(fee_sum, 2)])
            idx += 1

        ws.append([])
        ws.append(["汇总", "", "", ""])
        ws.append(["本月总入库车辆数", total_records, "车场总收入(元)", round(total_income, 2)])

        save_path = filedialog.asksaveasfilename(
            title="保存月报",
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx")],
            initialfile=f"月报_{month}.xlsx"
        )
        if not save_path:
            return
        wb.save(save_path)
        self.var_report.set(f"已导出：{save_path}")

    # ---- 用户管理（管理员：增删改普通用户）----
    def _admin_users_ui(self, parent):
        bar = ttk.Frame(parent)
        bar.pack(fill="x")

        ttk.Button(bar, text="刷新", command=self._refresh_users).pack(side="left", padx=4)
        ttk.Button(bar, text="添加普通用户", command=self._user_add_dialog).pack(side="left", padx=4)
        ttk.Button(bar, text="删除选中用户", command=self._user_del_selected).pack(side="left", padx=4)

        cols = ("id", "username", "role", "plate")
        self.tree_users = ttk.Treeview(parent, columns=cols, show="headings", height=18)
        for c, t, w in [
            ("id", "ID", 60),
            ("username", "用户名", 160),
            ("role", "角色", 100),
            ("plate", "绑定车牌", 140),
        ]:
            self.tree_users.heading(c, text=t)
            self.tree_users.column(c, width=w, anchor="center")
        self.tree_users.pack(fill="both", expand=True, pady=8)
        self._refresh_users()

    def _refresh_users(self):
        rows = db.user_list()
        for i in self.tree_users.get_children():
            self.tree_users.delete(i)
        for r in rows:
            self.tree_users.insert("", "end", values=r)

    def _user_add_dialog(self):
        win = tk.Toplevel(self)
        win.title("添加普通用户")
        win.geometry("360x220")

        ttk.Label(win, text="用户名").pack(pady=6)
        e1 = ttk.Entry(win, width=26); e1.pack()
        ttk.Label(win, text="密码").pack(pady=6)
        e2 = ttk.Entry(win, width=26); e2.pack()
        ttk.Label(win, text="绑定车牌(逗号分隔，可空)").pack(pady=6)
        e3 = ttk.Entry(win, width=26); e3.pack()

        def ok():
            u = e1.get().strip()
            p = e2.get().strip()

            raw = e3.get().strip()  # 例如：ABC123, DEF456, GHI789
            plates = [only_allow_0_9_A_F(x.strip()) for x in raw.split(",") if x.strip()]
            plates = [x for x in plates if x]  # 兜底去空

            if not u or not p:
                messagebox.showerror("错误", "用户名和密码不能为空")
                return

            # plates 允许为空：表示先不绑定，后续让管理员再绑定也行
            try:
                db.user_add(u, p, "user", plates)
                messagebox.showinfo("成功", "已添加用户")
                win.destroy()
                self._refresh_users()
            except Exception as ex:
                messagebox.showerror("错误", str(ex))

        ttk.Button(win, text="确定", command=ok).pack(pady=12)

    def _user_del_selected(self):
        sel = self.tree_users.selection()
        if not sel:
            return
        vals = self.tree_users.item(sel[0])["values"]
        uid = vals[0]
        if messagebox.askyesno("确认", f"删除用户 ID={uid} ?"):
            db.user_del(uid)
            self._refresh_users()

    # ---- 车辆管理（管理员：增删改）----
    def _admin_vehicle_ui(self, parent):
        bar = ttk.Frame(parent)
        bar.pack(fill="x")

        ttk.Button(bar, text="刷新", command=self._refresh_vehicles).pack(side="left", padx=4)
        ttk.Button(bar, text="添加/更新车辆", command=self._veh_add_dialog).pack(side="left", padx=4)
        ttk.Button(bar, text="删除选中车辆", command=self._veh_del_selected).pack(side="left", padx=4)

        cols = ("plate", "owner", "phone")
        self.tree_veh = ttk.Treeview(parent, columns=cols, show="headings", height=18)
        for c, t, w in [
            ("plate", "车牌照", 140),
            ("owner", "车主", 160),
            ("phone", "电话", 160),
        ]:
            self.tree_veh.heading(c, text=t)
            self.tree_veh.column(c, width=w, anchor="center")
        self.tree_veh.pack(fill="both", expand=True, pady=8)
        self._refresh_vehicles()

    def _refresh_vehicles(self):
        rows = db.vehicle_list()
        for i in self.tree_veh.get_children():
            self.tree_veh.delete(i)
        for r in rows:
            self.tree_veh.insert("", "end", values=r)

    def _veh_add_dialog(self):
        win = tk.Toplevel(self)
        win.title("添加/更新车辆")
        win.geometry("360x240")

        ttk.Label(win, text="车牌照(0-9/A-F)").pack(pady=6)
        e1 = ttk.Entry(win, width=26); e1.pack()
        ttk.Label(win, text="车主").pack(pady=6)
        e2 = ttk.Entry(win, width=26); e2.pack()
        ttk.Label(win, text="电话").pack(pady=6)
        e3 = ttk.Entry(win, width=26); e3.pack()

        def ok():
            plate = only_allow_0_9_A_F(e1.get().strip())
            if not plate:
                messagebox.showerror("错误", "车牌照不能为空")
                return
            db.vehicle_add(plate, e2.get().strip(), e3.get().strip())
            win.destroy()
            self._refresh_vehicles()

        ttk.Button(win, text="确定", command=ok).pack(pady=12)

    def _veh_del_selected(self):
        sel = self.tree_veh.selection()
        if not sel:
            return
        plate = self.tree_veh.item(sel[0])["values"][0]
        if messagebox.askyesno("确认", f"删除车辆 {plate} ?"):
            db.vehicle_del(plate)
            self._refresh_vehicles()

if __name__ == "__main__":
    App().mainloop()
