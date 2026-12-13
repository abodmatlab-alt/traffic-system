import itertools
import os
import tempfile
import time
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ultralytics import YOLO


st.set_page_config(
    page_title="نظام المراقبة المرورية الذكي | AI Traffic Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Cairo', sans-serif;
        direction: rtl;
        text-align: right;
    }
    .stApp { background: radial-gradient(circle at top right, #0f172a, #020617); color: #f8fafc; }
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.92);
        border-left: 1px solid rgba(56, 189, 248, 0.15);
    }
    .hero-header {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px; padding: 20px 28px; margin-bottom: 24px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35); backdrop-filter: blur(12px);
    }
    .hero-title {
        font-size: 1.85rem; font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0;
    }
    .hero-subtitle { color: #94a3b8; font-size: 0.95rem; margin-top: 6px; }

    .kpi-card {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px; padding: 12px 16px; margin-bottom: 12px;
        transition: all 0.25s ease; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
    }
    .kpi-card:hover { border-color: rgba(56, 189, 248, 0.5); transform: translateY(-2px); }
    .kpi-total {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.2), rgba(99, 102, 241, 0.2));
        border: 1px solid rgba(56, 189, 248, 0.45);
    }
    .kpi-down { border-color: rgba(245, 158, 11, 0.5); }
    .kpi-up   { border-color: rgba(16, 185, 129, 0.5); }
    .kpi-peak { border-color: rgba(239, 68, 68, 0.5); }
    .kpi-label { font-size: 0.85rem; color: #cbd5e1; font-weight: 600; margin-bottom: 2px; }
    .kpi-value { font-size: 1.7rem; font-weight: 800; color: #ffffff; line-height: 1.15; }
    .kpi-sub { font-size: 0.8rem; color: #94a3b8; margin-top: 2px; }
    .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }

    .stButton > button {
        width: 100%; border-radius: 10px; font-weight: 700;
        padding: 0.6rem 1rem; transition: all 0.2s ease; border: none;
    }
    div[data-testid="stButton"]:first-of-type button {
        background: linear-gradient(90deg, #0284c7, #4f46e5); color: white;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.4);
    }
    div[data-testid="stButton"]:first-of-type button:hover { opacity: 0.92; transform: scale(1.01); }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CLASS_AR = {"car": "سيارة", "truck": "شاحنة", "bus": "باص", "motorcycle": "دراجة"}
CLASS_ICON = {"car": "🚗", "truck": "🚚", "bus": "🚌", "motorcycle": "🏍️"}
CLASS_COLOR = {"سيارة": "#38bdf8", "شاحنة": "#f59e0b", "باص": "#10b981", "دراجة": "#a78bfa"}
HEAT_SCALE = 4
_uid = itertools.count()
REFRESH_EVERY = 30


defaults = {
    "running": False,
    "events": [],
    "in_frame": 0,
    "heat": None,
    "bg": None,
    "temp_video_path": None,
    "upload_sig": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


st.markdown(
    """
    <div class="hero-header">
        <div class="hero-title">🚦 نظام التحليل والإحصاء المروري الذكي</div>
        <div class="hero-subtitle">منصة الرؤية الحاسوبية لكشف وتتبع وتصنيف المركبات وتحليل الاتجاه والازدحام</div>
    </div>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown("### ⚙️ لوحة التحكم والإعدادات")
    source_option = st.radio(
        "مصدر البث المرئي:",
        ("📁 رفع فيديو مسجل", "📹 كاميرا مباشرة / رابط RTSP"),
    )

    st.markdown("---")
    st.markdown("### 🎯 معايرة الخوارزمية")
    confidence = st.slider("حد الثقة (Confidence):", 0.1, 1.0, 0.5, 0.05)
    line_position = st.slider("موقع خط العد (% من الارتفاع):", 10, 90, 55)
    offset_margin = st.slider("نطاق الأمان للخط (Pixels):", 5, 40, 15)
    frame_skip = st.slider("تخطي الإطارات (للسرعة، للفيديو المسجل):", 1, 5, 1)

    st.markdown("---")
    st.markdown("### 🧭 الاتجاهات والازدحام")
    name_down = st.text_input("اسم الاتجاه ⬇️ (نازل بالصورة):", "اتجاه الدخول ⬇️")
    name_up = st.text_input("اسم الاتجاه ⬆️ (طالع بالصورة):", "اتجاه الخروج ⬆️")
    congestion_limit = st.slider(
        "حد الازدحام (عدد المركبات بالمشهد):", 4, 60, 15,
        help="أقل من نصف الحد = سالك، أقل من الحد = متوسط، فوقه = مزدحم",
    )

    st.markdown("---")
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        start_clicked = st.button("▶️ تشغيل")
    with col_btn2:
        stop_clicked = st.button("⏹️ إيقاف")

    if start_clicked:
        st.session_state.running = True
        st.session_state.events = []
        st.session_state.in_frame = 0
        st.session_state.heat = None
        st.session_state.bg = None

    if stop_clicked:
        st.session_state.running = False

DIR_NAMES = {"down": name_down, "up": name_up}


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()


is_live = source_option != "📁 رفع فيديو مسجل"
video_source = None
if not is_live:
    uploaded_file = st.sidebar.file_uploader(
        "اختر ملف الفيديو (MP4, AVI, MOV)", type=["mp4", "avi", "mov"]
    )
    if uploaded_file is not None:
        sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.upload_sig != sig or not (
            st.session_state.temp_video_path
            and os.path.exists(st.session_state.temp_video_path)
        ):
            old = st.session_state.temp_video_path
            if old and os.path.exists(old):
                try:
                    os.remove(old)
                except OSError:
                    pass
            suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
                tfile.write(uploaded_file.getvalue())
                st.session_state.temp_video_path = tfile.name
            st.session_state.upload_sig = sig
        video_source = st.session_state.temp_video_path
else:
    cam_input = st.sidebar.text_input("رقم الكاميرا (0) أو رابط البث المباشر:", "0")
    video_source = int(cam_input) if cam_input.isdigit() else cam_input.strip()


def build_df(events):
    cols = ["id", "class", "dir", "t_sec", "minute"]
    if not events:
        return pd.DataFrame(columns=cols + ["type_ar", "dir_name", "time", "min_no"])
    df = pd.DataFrame(events)
    df["type_ar"] = df["class"].map(CLASS_AR)
    df["dir_name"] = df["dir"].map(DIR_NAMES)
    df["time"] = df["t_sec"].apply(lambda s: f"{int(s // 60):02d}:{int(s % 60):02d}")
    df["min_no"] = df["minute"] + 1
    return df


def per_minute_table(df):
    if df.empty:
        return pd.DataFrame()
    p = df.groupby(["min_no", "dir_name"]).size().unstack(fill_value=0)
    p = p.reindex(range(1, int(df["min_no"].max()) + 1), fill_value=0)
    p["الإجمالي"] = p.sum(axis=1)
    return p.reset_index().rename(columns={"min_no": "الدقيقة"})


def congestion_level(in_frame):
    if in_frame < congestion_limit * 0.5:
        return "سالك 🟢"
    if in_frame < congestion_limit:
        return "متوسط 🟡"
    return "مزدحم 🔴"


def card(label, value, icon="", cls="", sub=""):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card {cls}"><div class="kpi-label">{icon} {label}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>'
    )


def render_kpis(events, in_frame):
    total = len(events)
    by_class = Counter(e["class"] for e in events)
    by_dir = Counter(e["dir"] for e in events)

    ph["total"].markdown(
        card("إجمالي المركبات", total, "🚘", "kpi-total"), unsafe_allow_html=True
    )
    ph["live"].markdown(
        card(
            "الحالة المرورية الآن",
            congestion_level(in_frame),
            "🚦",
            sub=f"{in_frame} مركبة داخل المشهد",
        ),
        unsafe_allow_html=True,
    )
    ph["dirs"].markdown(
        '<div class="kpi-grid">'
        + card(DIR_NAMES["down"], by_dir["down"], "", "kpi-down")
        + card(DIR_NAMES["up"], by_dir["up"], "", "kpi-up")
        + "</div>",
        unsafe_allow_html=True,
    )

    if events:
        minutes = Counter(e["minute"] for e in events)
        pm, pv = max(minutes.items(), key=lambda x: x[1])
        peak_html = card("أكثر دقيقة ازدحامًا", f"الدقيقة {pm + 1}", "🔥", "kpi-peak", f"{pv} مركبة")
    else:
        peak_html = card("أكثر دقيقة ازدحامًا", "—", "🔥", "kpi-peak")
    ph["peak"].markdown(peak_html, unsafe_allow_html=True)

    ph["classes"].markdown(
        '<div class="kpi-grid">'
        + "".join(
            card(CLASS_AR[c], by_class[c], CLASS_ICON[c])
            for c in ("car", "truck", "bus", "motorcycle")
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def style_fig(fig, title, h=330):
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Cairo, sans-serif", color="#e2e8f0"),
        margin=dict(l=10, r=10, t=55, b=10),
        height=h,
        legend_title_text="",
    )
    return fig


def render_charts(df):
    if df.empty:
        chart_phs[0].info("لا توجد بيانات بعد. ابدأ التحليل لتظهر الرسوم البيانية.")
        for p in chart_phs[1:]:
            p.empty()
        return

    tot = df.groupby("min_no").size()
    full = tot.reindex(range(1, int(tot.index.max()) + 1), fill_value=0)
    peak = full.idxmax()
    colors = ["#ef4444" if m == peak else "#38bdf8" for m in full.index]
    f1 = go.Figure(go.Bar(x=full.index, y=full.values, marker_color=colors))
    f1.update_xaxes(title="الدقيقة", dtick=1)
    f1.update_yaxes(title="عدد المركبات")
    chart_phs[0].plotly_chart(
        style_fig(f1, "عدد المركبات في كل دقيقة (الأحمر = وقت الذروة)"),
        use_container_width=True, key=f"chart0_{next(_uid)}",
    )

    g = df.groupby(["min_no", "dir_name"]).size().reset_index(name="count")
    f2 = px.bar(
        g, x="min_no", y="count", color="dir_name", barmode="group",
        labels={"min_no": "الدقيقة", "count": "العدد", "dir_name": "الاتجاه"},
        color_discrete_sequence=["#f59e0b", "#10b981"],
    )
    f2.update_xaxes(dtick=1)
    chart_phs[1].plotly_chart(
        style_fig(f2, "حركة المركبات حسب الاتجاه والوقت"), use_container_width=True, key=f"chart1_{next(_uid)}"
    )

    c = df.groupby("type_ar").size().reset_index(name="count")
    f3 = px.pie(
        c, names="type_ar", values="count", hole=0.55,
        color="type_ar", color_discrete_map=CLASS_COLOR,
    )
    chart_phs[2].plotly_chart(
        style_fig(f3, "توزيع أنواع المركبات"), use_container_width=True, key=f"chart2_{next(_uid)}"
    )

    d = df.groupby(["dir_name", "type_ar"]).size().reset_index(name="count")
    f4 = px.bar(
        d, x="dir_name", y="count", color="type_ar", barmode="group",
        labels={"dir_name": "الاتجاه", "count": "العدد", "type_ar": "النوع"},
        color_discrete_map=CLASS_COLOR,
    )
    chart_phs[3].plotly_chart(
        style_fig(f4, "أنواع المركبات في كل اتجاه"), use_container_width=True, key=f"chart3_{next(_uid)}"
    )

    e = df.groupby(["min_no", "type_ar"]).size().reset_index(name="count")
    f5 = px.bar(
        e, x="min_no", y="count", color="type_ar", barmode="stack",
        labels={"min_no": "الدقيقة", "count": "العدد", "type_ar": "النوع"},
        color_discrete_map=CLASS_COLOR,
    )
    f5.update_xaxes(dtick=1)
    chart_phs[4].plotly_chart(
        style_fig(f5, "أنواع المركبات في كل دقيقة"), use_container_width=True, key=f"chart4_{next(_uid)}"
    )

    s = df.sort_values("t_sec").copy()
    s["cum"] = s.groupby("dir_name").cumcount() + 1
    s["t_min"] = s["t_sec"] / 60
    f6 = px.line(
        s, x="t_min", y="cum", color="dir_name",
        labels={"t_min": "الزمن (دقيقة)", "cum": "التراكم", "dir_name": "الاتجاه"},
        color_discrete_sequence=["#f59e0b", "#10b981"],
    )
    chart_phs[5].plotly_chart(
        style_fig(f6, "التراكم الزمني للمركبات لكل اتجاه"), use_container_width=True, key=f"chart5_{next(_uid)}"
    )


def render_log(df):
    if df.empty:
        log_ph.info("سجل المركبات فارغ حاليًا.")
        return
    view = (
        df[["id", "type_ar", "dir_name", "time"]]
        .rename(columns={"id": "ID", "type_ar": "النوع", "dir_name": "الاتجاه", "time": "وقت العبور"})
        .iloc[::-1]
        .head(300)
    )
    log_ph.dataframe(view, use_container_width=True, hide_index=True)


def make_heatmap():
    heat, bg = st.session_state.heat, st.session_state.bg
    if heat is None or bg is None or heat.max() <= 0:
        return None
    h = cv2.GaussianBlur(heat, (0, 0), 3)
    h = (h / h.max() * 255).astype(np.uint8)
    h = cv2.resize(h, (bg.shape[1], bg.shape[0]))
    colored = cv2.applyColorMap(h, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(bg, 0.45, colored, 0.55, 0)
    out = np.where((h > 12)[..., None], blended, bg)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def render_heat():
    img = make_heatmap()
    if img is None:
        heat_ph.info("خريطة الكثافة تظهر بعد بدء التحليل.")
    else:
        heat_ph.image(img, caption="أماكن تركّز حركة المركبات", use_container_width=True)


def refresh_dashboard(heavy=True):
    events = st.session_state.events
    render_kpis(events, st.session_state.in_frame)
    if heavy:
        df = build_df(events)
        render_charts(df)
        render_log(df)
        render_heat()


main_col, stats_col = st.columns([3.0, 1.3], gap="large")

with main_col:
    st.markdown("#### 🎥 شاشة العرض والتحليل المباشر")
    frame_placeholder = st.empty()
    status_placeholder = st.empty()
    if not st.session_state.running:
        frame_placeholder.info(
            "اختر مصدر الفيديو من القائمة الجانبية ثم اضغط على زر (تشغيل) لبدء التحليل."
        )

with stats_col:
    st.markdown("#### 📊 الإحصائيات اللحظية")
    ph = {
        "total": st.empty(),
        "live": st.empty(),
        "dirs": st.empty(),
        "peak": st.empty(),
        "classes": st.empty(),
    }
    download_ph1 = st.empty()
    download_ph2 = st.empty()

st.markdown("---")
tab_charts, tab_log, tab_heat = st.tabs(
    ["📈 التحليلات والرسوم البيانية", "🧾 سجل المركبات (ID)", "🗺️ خريطة الكثافة"]
)
with tab_charts:
    r1 = st.columns(2)
    r2 = st.columns(2)
    r3 = st.columns(2)
    chart_phs = [
        r1[0].empty(), r1[1].empty(),
        r2[0].empty(), r2[1].empty(),
        r3[0].empty(), r3[1].empty(),
    ]
with tab_log:
    log_ph = st.empty()
with tab_heat:
    heat_ph = st.empty()


if st.session_state.running:
    if video_source is None or video_source == "":
        status_placeholder.warning("⚠️ يرجى اختيار ملف فيديو أو إدخال مصدر بث صالح أولاً.")
        st.session_state.running = False
    else:
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            status_placeholder.error("❌ تعذر فتح مصدر الفيديو أو الكاميرا.")
            st.session_state.running = False
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps != fps or fps <= 0 or fps > 120:
                fps = 30.0

            events = st.session_state.events
            track_history = {}
            counted_ids = set()
            id_dir = {}
            start_wall = time.time()
            frame_idx = 0
            processed = 0

            while cap.isOpened() and st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    status_placeholder.success("✅ اكتمل تحليل الفيديو بنجاح.")
                    break

                frame_idx += 1
                if not is_live and frame_skip > 1:
                    for _ in range(frame_skip - 1):
                        if cap.grab():
                            frame_idx += 1

                t_sec = (time.time() - start_wall) if is_live else frame_idx / fps

                height, width, _ = frame.shape
                line_y = int(height * (line_position / 100))

                if st.session_state.bg is None:
                    st.session_state.bg = frame.copy()
                    st.session_state.heat = np.zeros(
                        (height // HEAT_SCALE + 1, width // HEAT_SCALE + 1), dtype=np.float32
                    )
                heat = st.session_state.heat

                results = model.track(
                    frame,
                    persist=True,
                    conf=confidence,
                    classes=list(CLASS_IDS.keys()),
                    tracker="bytetrack.yaml",
                    verbose=False,
                )

                overlay = frame.copy()
                cv2.rectangle(
                    overlay,
                    (0, max(0, line_y - offset_margin)),
                    (width, min(height, line_y + offset_margin)),
                    (56, 189, 248),
                    -1,
                )
                cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
                cv2.line(frame, (0, line_y), (width, line_y), (56, 189, 248), 3)

                in_frame = 0
                boxes_obj = results[0].boxes
                if boxes_obj is not None and boxes_obj.id is not None:
                    boxes = boxes_obj.xyxy.cpu().numpy()
                    ids = boxes_obj.id.int().cpu().tolist()
                    clss = boxes_obj.cls.int().cpu().tolist()

                    for box, track_id, cls in zip(boxes, ids, clss):
                        if cls not in CLASS_IDS:
                            continue
                        in_frame += 1

                        x1, y1, x2, y2 = map(int, box)
                        cx, cy = (x1 + x2) // 2, y2
                        cname = CLASS_IDS[cls]

                        hy = min(max(cy // HEAT_SCALE, 0), heat.shape[0] - 1)
                        hx = min(max(cx // HEAT_SCALE, 0), heat.shape[1] - 1)
                        heat[hy, hx] += 1

                        if track_id not in counted_ids and track_id in track_history:
                            prev_cy = track_history[track_id]
                            direction = None
                            if prev_cy < line_y <= cy:
                                direction = "down"
                            elif prev_cy > line_y >= cy:
                                direction = "up"
                            if direction:
                                counted_ids.add(track_id)
                                id_dir[track_id] = direction
                                events.append(
                                    {
                                        "id": track_id,
                                        "class": cname,
                                        "dir": direction,
                                        "t_sec": round(t_sec, 2),
                                        "minute": int(t_sec // 60),
                                    }
                                )
                        track_history[track_id] = cy

                        is_counted = track_id in counted_ids
                        box_color = (16, 185, 129) if is_counted else (245, 158, 11)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                        cv2.circle(frame, (cx, cy), 5, (239, 68, 68), -1)

                        label = f"#{track_id} {cname.upper()}"
                        if is_counted:
                            label += " DOWN" if id_dir[track_id] == "down" else " UP"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                        top_label_y = max(th + 8, y1)
                        cv2.rectangle(
                            frame,
                            (x1, top_label_y - th - 8),
                            (x1 + tw + 6, top_label_y),
                            box_color,
                            -1,
                        )
                        cv2.putText(
                            frame, label, (x1 + 3, top_label_y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 23, 42), 2,
                        )

                st.session_state.in_frame = in_frame
                cv2.putText(
                    frame, f"IN FRAME: {in_frame}  TOTAL: {len(events)}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                )

                processed += 1
                refresh_dashboard(heavy=(processed % REFRESH_EVERY == 0))

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            cap.release()
            st.session_state.running = False
            st.session_state.in_frame = 0


refresh_dashboard(heavy=True)


if st.session_state.events:
    df_all = build_df(st.session_state.events)

    log_csv = (
        df_all[["id", "type_ar", "dir_name", "time", "t_sec"]]
        .rename(columns={"id": "ID", "type_ar": "النوع", "dir_name": "الاتجاه",
                         "time": "وقت العبور", "t_sec": "الثانية"})
        .to_csv(index=False)
        .encode("utf-8-sig")
    )
    download_ph1.download_button(
        label="📥 تحميل سجل المركبات (CSV)",
        data=log_csv,
        file_name="vehicles_log.csv",
        mime="text/csv",
        key="download_log_csv",
    )

    pm = per_minute_table(df_all)
    download_ph2.download_button(
        label="📥 تحميل الإحصاء الدقيقي (CSV)",
        data=pm.to_csv(index=False).encode("utf-8-sig"),
        file_name="traffic_per_minute.csv",
        mime="text/csv",
        key="download_minute_csv",
    )
    