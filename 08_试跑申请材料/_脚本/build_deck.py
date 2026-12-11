"""Build the 7-slide rural driverless-delivery trial application deck.

usage: python -I build_deck.py <assets_dir> <out.pptx>

Every number on the slides comes from project records; sources are in each
slide's speaker notes. Change the deck by editing this script and rebuilding.
"""
import os
import sys

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

A, OUT = sys.argv[1], sys.argv[2]
FONT = "Microsoft YaHei"
TOTAL = 8


def rgb(h):
    return RGBColor.from_string(h)


NAVY, RED, INK, MUTED = rgb("0F2A44"), rgb("D71519"), rgb("1F2937"), rgb("5B6573")
TINT, REDTINT, WHITE = rgb("EEF2F7"), rgb("FBECEC"), rgb("FFFFFF")
LIGHT, RULE, PINK = rgb("D5DEE9"), rgb("C3CDD9"), rgb("F5B7B9")
MID, CENTER, LEFT, RIGHT = MSO_ANCHOR.MIDDLE, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.RIGHT

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def asset(name):
    return os.path.join(A, name)


def R(t, size=16, color=INK, bold=False):
    return (t, size, color, bold)


def style_run(run, size, color, bold):
    f = run.font
    f.size, f.bold = Pt(size), bold
    f.color.rgb = color
    f.name = FONT
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", FONT)


def set_bullet(p, color="D71519"):
    ppr = p._p.get_or_add_pPr()
    ind = int(Inches(0.22))
    ppr.set("marL", str(ind))
    ppr.set("indent", str(-ind))
    clr = etree.SubElement(ppr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(ppr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(ppr, qn("a:buChar")).set("char", "•")


def text(slide, x, y, w, h, paras, align=LEFT, anchor=MSO_ANCHOR.TOP,
         bullet=False, space_after=0, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, runs in enumerate(paras):
        if isinstance(runs, tuple):
            runs = [runs]
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space_after:
            p.space_after = Pt(space_after)
        if bullet:
            set_bullet(p, bullet if isinstance(bullet, str) else "D71519")
        for t, size, color, bold in runs:
            r = p.add_run()
            r.text = t
            style_run(r, size, color, bold)
    return tb


def box(slide, x, y, w, h, fill, radius=0.0, alpha=None, name=None,
        shape=None):
    kind = shape or (MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE)
    shp = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if alpha is not None:
        clr = shp.fill._xPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
        etree.SubElement(clr, qn("a:alpha")).set("val", str(int(alpha * 100000)))
    shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def badge(slide, x, y, d, label, fill=RED, size=16):
    shp = box(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MID
    p = tf.paragraphs[0]
    p.alignment = CENTER
    r = p.add_run()
    r.text = label
    style_run(r, size, WHITE, True)
    return shp


def pill(slide, x, y, label, size=12, fill=NAVY, color=WHITE, alpha=None, h=0.36):
    w = 0.34 + len(label) * size / 72 * 0.98
    box(slide, x, y, w, h, fill, radius=0.5, alpha=alpha)
    text(slide, x, y, w, h, [R(label, size, color, True)], align=CENTER, anchor=MID)


def picture(slide, path, x, y, w, h, radius=None, name=None):
    iw, ih = Image.open(path).size
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    box_r, img_r = w / h, iw / ih
    if img_r > box_r:
        c = (1 - box_r / img_r) / 2
        pic.crop_left = c
        pic.crop_right = c
    elif img_r < box_r:
        c = (1 - img_r / box_r) / 2
        pic.crop_top = c
        pic.crop_bottom = c
    if radius:
        geom = pic._element.spPr.find(qn("a:prstGeom"))
        geom.set("prst", "roundRect")
        av = geom.find(qn("a:avLst"))
        if av is None:
            av = etree.SubElement(geom, qn("a:avLst"))
        gd = etree.SubElement(av, qn("a:gd"))
        gd.set("name", "adj")
        gd.set("fmla", f"val {int(radius * 100000)}")
    if name:
        pic.name = name
    return pic


def new_slide():
    return prs.slides.add_slide(BLANK)


def chrome(slide, n, kicker, title):
    text(slide, 0.6, 0.42, 9, 0.3, [R(kicker, 13, RED, True)])
    text(slide, 0.6, 0.74, 12.13, 0.65, [R(title, 28, NAVY, True)], name="Title")
    text(slide, 11.73, 7.02, 1.0, 0.25, [R(f"{n} / {TOTAL}", 10, MUTED)], align=RIGHT)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


# ---------------------------------------------------------------- 1 cover
s = new_slide()
picture(s, asset("ent_aerial.jpg"), 0, 0, 13.333, 7.5)
box(s, 0, 0, 13.333, 7.5, NAVY, alpha=0.58)
box(s, 0.6, 0.55, 1.35, 0.85, WHITE, radius=0.12)
s.shapes.add_picture(asset("ent_logo.png"), Inches(0.72), Inches(0.66), Inches(1.11))
pill(s, 0.6, 2.05, "试跑申请 · 汇报材料", size=13, fill=RED, h=0.42)
text(s, 0.6, 2.65, 12, 0.9, [R("农村无人配送物流车试跑申请", 44, WHITE, True)], name="Title")
text(s, 0.6, 3.65, 12, 0.5,
     [R("县乡村三级物流末端 · 视觉自动驾驶技术验证与分阶段试跑方案", 20, LIGHT)])
text(s, 0.6, 5.9, 9, 0.4, [[R("申报单位　", 15, LIGHT), R("云南云商汇网络科技有限公司", 15, WHITE, True)]])
text(s, 0.6, 6.35, 9, 0.4, [R("2026 年 12 月", 14, LIGHT)])
notes(s, "封面背景为《云商汇简介》封面航拍图（第 1 页）。申报单位按云商汇填写；是否联合学校共同申报，待确认后再改。")

# ---------------------------------------------------------------- 2 applicant
s = new_slide()
chrome(s, 2, "01  申报单位", "深耕县域物流到村，具备试跑落地的运营基础")
text(s, 0.6, 1.62, 5, 0.3, [R("发展历程", 14, MUTED, True)])
milestones = [
    ("2008", "云南省商务厅在南博会上主持云商汇平台开通"),
    ("2010", "与云南大学信息学院共建教学实习基地"),
    ("2015", "获商务部“全国电子商务示范企业”称号"),
    ("2020", "获阿里巴巴“数字乡村金牌服务商”"),
    ("2023", "研发自动化分拣线与无人配送物流车|并进入中试运行"),
]
y0, step = 2.0, 0.9
ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(1.78), Inches(y0 + 0.4),
                            Inches(1.78), Inches(y0 + 0.4 + 4 * step))
ln.line.color.rgb = RULE
ln.line.width = Pt(1.5)
for i, (yr, t) in enumerate(milestones):
    y = y0 + i * step
    text(s, 0.6, y, 0.95, 0.8, [R(yr, 20, RED, True)], anchor=MID)
    box(s, 1.70, y + 0.32, 0.16, 0.16, RED if i == 4 else NAVY, shape=MSO_SHAPE.OVAL)
    text(s, 2.05, y, 4.2, 0.8, [R(part, 15, INK, i == 4) for part in t.split("|")], anchor=MID)

text(s, 6.75, 1.62, 6, 0.3, [R("资质荣誉", 14, MUTED, True)])
picture(s, asset("ent_plaques.jpg"), 6.75, 2.0, 5.98, 1.35, radius=0.06)
text(s, 6.75, 3.62, 6, 0.3, [R("县域物流与商业体系落地案例（8 个县市）", 14, MUTED, True)])
counties = ["剑川县", "宁蒗县", "香格里拉市", "维西县", "双柏县", "漾濞县", "鹤庆县", "永平县"]
for i, c in enumerate(counties):
    x, y = 6.75 + (i % 4) * 1.526, 4.0 + (i // 4) * 0.62
    hot = c == "双柏县"
    box(s, x, y, 1.4, 0.48, RED if hot else TINT, radius=0.5)
    text(s, x, y, 1.4, 0.48, [R(c, 14, WHITE if hot else NAVY, True)], align=CENTER, anchor=MID)
cards = [("4 套自研物流系统", "定位调度、预配送拼配|运力共享、驿站连锁管理"),
         ("自研自动化分拣设备", "不挑场地、品牌通吃|可购、可租、可分期")]
for i, (h, d) in enumerate(cards):
    x = 6.75 + i * 3.06
    box(s, x, 5.35, 2.92, 1.13, TINT, radius=0.1)
    text(s, x + 0.22, 5.5, 2.48, 0.35, [R(h, 16, NAVY, True)])
    text(s, x + 0.22, 5.88, 2.48, 0.5, [R(part, 12, MUTED) for part in d.split("|")])
notes(s, "来源：《云商汇简介》第 2 页（发展历程、牌匾）、第 4 页（8 个县域案例）、第 11 页（自研系统与分拣设备）。"
         "双柏县标红，对应第 8 页拟申请的试跑地点。资料第 3 页的道路运输经营许可证有效期 2018-06-22 至 2022-06-22，已过期，未列入；如已换证可补上。")

# ---------------------------------------------------------------- 3 need
s = new_slide()
chrome(s, 3, "02  需求背景", "乡村末梢配送：路远、人散、车难开")
pains = [
    ("快递网络止于县城", "主流快递多止于县级代理，未延伸到乡、村两级"),
    ("山区路远人散，成本高", "道路条件差、里程长、人口分散|常规物流模式难以覆盖所有村庄"),
    ("末端自动化水平低", "末端配送缺少适配的信息化技术与高效自动化设备"),
]
for i, (h, d) in enumerate(pains):
    y = 1.72 + i * 1.22
    badge(s, 0.6, y, 0.5, str(i + 1))
    text(s, 1.3, y - 0.02, 4.6, 0.4, [R(h, 17, NAVY, True)])
    text(s, 1.3, y + 0.42, 4.6, 0.75, [R(part, 14, INK) for part in d.split("|")])
box(s, 0.6, 5.4, 5.3, 1.15, NAVY, radius=0.1)
text(s, 0.85, 5.5, 4.8, 0.95,
     [[R("试跑目标　", 14, PINK, True), R("以低速无人配送车承担乡镇物流点", 14, WHITE)],
      [R("到村级服务站的固定线路运输，补齐末端运力", 14, WHITE)]],
     anchor=MID)
# coverage matrix: county / township / village, from the enterprise's competition table
box(s, 6.3, 1.65, 6.43, 3.55, TINT, radius=0.05)
text(s, 6.55, 1.83, 6, 0.35, [R("县、乡、村三级物流覆盖对比", 16, NAVY, True)])
cols = ["县级", "乡镇", "村级"]
CX, CW = 8.85, 1.25
for j, c in enumerate(cols):
    text(s, CX + j * CW, 2.32, CW, 0.3, [R(c, 13, MUTED, True)], align=CENTER)
rows = [("邮政", "YYP"), ("通达系、极兔", "YP-"), ("京东", "PP-"), ("美团", "PP-"), ("云商汇", "YYY")]
CELL = {"Y": ("覆盖", NAVY, WHITE), "P": ("部分", LIGHT, NAVY), "-": ("未覆盖", None, MUTED)}
for i, (name, marks) in enumerate(rows):
    y = 2.72 + i * 0.47
    ours = name == "云商汇"
    if ours:
        box(s, 6.42, y - 0.04, 6.2, 0.46, REDTINT, radius=0.3)
    text(s, 6.6, y, 2.2, 0.38, [R(name, 14, RED if ours else INK, True)], anchor=MID)
    for j, m in enumerate(marks):
        label, fill, color = CELL[m]
        if ours:
            fill, color = RED, WHITE
        x = CX + j * CW + 0.15
        if fill is not None:
            box(s, x, y + 0.02, 0.95, 0.34, fill, radius=0.5)
        text(s, x, y + 0.02, 0.95, 0.34, [R(label, 12, color, True)], align=CENTER, anchor=MID)


def arrow(slide, x0, y0, x1, y1, color, width=2.25):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
    ln.line.color.rgb = color
    ln.line.width = Pt(width)
    etree.SubElement(ln.line._get_or_add_ln(), qn("a:tailEnd")).set("type", "triangle")
    return ln


# where the trial sits in the chain
nodes = [("县级分拣中心", NAVY, WHITE), ("乡镇物流点", NAVY, WHITE), ("村级服务站", RED, WHITE)]
NW, xs = 1.75, [6.3, 8.64, 10.98]
for (label, fill, color), x in zip(nodes, xs):
    box(s, x, 5.45, NW, 0.56, fill, radius=0.2)
    text(s, x, 5.45, NW, 0.56, [R(label, 14, color, True)], align=CENTER, anchor=MID)
arrow(s, xs[0] + NW + 0.07, 5.73, xs[1] - 0.07, 5.73, RULE)
arrow(s, xs[1] + NW + 0.07, 5.73, xs[2] - 0.07, 5.73, RED, width=3)
text(s, xs[0], 6.12, NW + 0.6, 0.3, [R("现有干线运输", 12, MUTED)])
box(s, xs[1] + 0.9, 6.13, 3.0, 0.4, REDTINT, radius=0.5)
text(s, xs[1] + 0.9, 6.13, 3.0, 0.4, [R("本次试跑：无人配送车固定线路", 13, RED, True)],
     align=CENTER, anchor=MID)
notes(s, "左侧三条与右侧覆盖对比都依据《云商汇简介》第 9 页“竞争分析”（企业自述）。原表中中通、韵达、圆通、申通、极兔五家"
         "情况相同（县级覆盖、乡镇部分、村级未覆盖），合并为“通达系、极兔”一行；原表的“其它”一行和商品下乡、上行销售两列未列出。"
         "下方示意说明试跑承担的是乡镇物流点到村级服务站这一段。")

# ---------------------------------------------------------------- 4 existing base (teacher's vehicle)
s = new_slide()
chrome(s, 4, "03  已有基础", "云商汇无人配送物流车：线控实验车、远程控制与调度平台")
base = [("2023 年起研发，已进入中试运行", "无人配送物流车与自动化分拣流水线同步研发|按企业资料记载，已进入中试运行阶段"),
        ("线控实验车：车载电脑直接控车", "挡位、油门、刹车推杆、转向均由 AT 指令控制|车载电脑在局域网接收指令，并可读回车辆状态"),
        ("远程中继与手机控制页", "车辆向云商汇中继注册编号，控制端经中继下发指令|手机扫码即可打开网页控制页"),
        ("调度平台与真实线路数据", "车辆实时定位、智能调度、轨迹回放、车载货物查看|合作物流车行车记录仪录像，用于本项目开发验证")]
for i, (h, d) in enumerate(base):
    y = 1.65 + i * 1.22
    box(s, 0.6, y, 6.15, 1.1, TINT, radius=0.08)
    badge(s, 0.82, y + 0.3, 0.5, str(i + 1), size=15)
    text(s, 1.55, y + 0.14, 5.0, 0.35, [R(h, 16, NAVY, True)])
    text(s, 1.55, y + 0.5, 5.0, 0.55, [R(part, 12, INK) for part in d.split("|")])
# control chain of the experimental vehicle (per the control protocol)
box(s, 7.0, 1.65, 5.73, 2.8, TINT, radius=0.05)
text(s, 7.25, 1.8, 5.2, 0.35, [R("实验车控制链路（按《自动驾驶实验车控制协议》）", 14, NAVY, True)])
chain = [("控制端", "软件 / 网页 / 手机", NAVY), ("车载电脑", "局域网 UDP 接收", NAVY), ("执行机构", "挡位·油门·刹车·转向", RED)]
for k, (h, sub, fill) in enumerate(chain):
    x = 7.2 + k * 1.95
    box(s, x, 2.3, 1.45, 0.5, fill, radius=0.2)
    text(s, x, 2.3, 1.45, 0.5, [R(h, 14, WHITE, True)], align=CENTER, anchor=MID)
    text(s, x - 0.25, 2.86, 1.95, 0.28, [R(sub, 11, MUTED)], align=CENTER)
    if k < 2:
        arrow(s, x + 1.5, 2.55, x + 1.9, 2.55, RULE)
cmds = [("挂挡", "AT+D249 / B249 / R249"), ("油门", "AT+Yn（0–254）"),
        ("刹车", "AT+Xb · 急刹 AT+B1"), ("转向", "AT+TLt / TRt（0–30）")]
for k, (h, c) in enumerate(cmds):
    x, y = 7.2 + (k % 2) * 2.7, 3.3 + (k // 2) * 0.55
    box(s, x, y, 2.6, 0.45, WHITE, radius=0.3)
    text(s, x + 0.15, y, 2.4, 0.45, [[R(h + "　", 12, RED, True), R(c, 11, INK)]], anchor=MID)
picture(s, asset("ent_platform.jpg"), 7.0, 4.6, 5.73, 1.85, radius=0.05)
pill(s, 7.14, 4.74, "云商汇县乡村数据平台", size=12, alpha=0.8)
notes(s, "来源：《云商汇简介》第 2 页（2023 年无人配送物流车研发并进入中试运行）、第 5 页（产学研：为自动驾驶车与 AI 智能装备研发提供协作通道）、"
         "第 7–8 页（车辆定位、调度、轨迹回放与县乡村数据平台）；模拟软件目录中的《自动驾驶实验车控制协议》（指令与取值范围）；"
         "云商汇中继程序的注册与转发方式见 07_整理记录/模拟车辆接入_v0.32.0_20261202/说明.md。"
         "企业资料里没有无人车的照片、车型、载重和中试里程，也无法另外取得，所以本页只写资料中有依据的内容，不配车辆照片。")

# ---------------------------------------------------------------- 5 technology
s = new_slide()
chrome(s, 5, "04  技术方案", "纯视觉感知 + 规则化安全决策的车端自动驾驶软件")
steps = [("01", "画面输入", "单目前视记录仪画面|雨刷遮挡检测|读取画面车速、GPS"),
         ("02", "路面识别", "SegFormer 路面分割|困难帧大模型复核|无车道线山路可用"),
         ("03", "中线与转向", "逐行提取道路边界|中线拟合、卡尔曼平滑|方向盘建议转角"),
         ("04", "障碍物与决策", "YOLO 检测与跟踪|单目估距、碰撞时间|正常 / 减速 / 停车"),
         ("05", "车辆接入", "按协议控制实验车|UDP / TCP / 中继|看门狗与急停")]
for i, (num, h, d) in enumerate(steps):
    x = 0.6 + i * 2.47
    box(s, x, 1.62, 2.25, 2.2, RED if i == 4 else TINT, radius=0.08)
    fg, sub = (WHITE, WHITE) if i == 4 else (NAVY, INK)
    text(s, x + 0.2, 1.8, 1.85, 0.25, [R(num, 12, PINK if i == 4 else RED, True)])
    text(s, x + 0.2, 2.07, 1.85, 0.4, [R(h, 16, fg, True)])
    text(s, x + 0.2, 2.55, 1.9, 1.15, [R(part, 12, sub) for part in d.split("|")],
         bullet="FFFFFF" if i == 4 else True, space_after=3)
    if i < 4:
        box(s, x + 2.29, 2.57, 0.14, 0.3, RULE, shape=MSO_SHAPE.CHEVRON)
picture(s, asset("tech_curve.jpg"), 0.6, 4.0, 4.71, 2.45, radius=0.03)
picture(s, asset("tech_detect.jpg"), 5.46, 4.0, 4.71, 2.45, radius=0.03)
text(s, 0.6, 6.58, 4.71, 0.3, [[R("弯道　", 13, RED, True), R("识别路面，建议转角 −23.2°（右转）", 13, INK)]])
text(s, 5.46, 6.58, 4.71, 0.3, [[R("障碍物　", 13, RED, True), R("路边货车，估距约 20.6 m，建议减速", 13, INK)]])
box(s, 10.32, 4.0, 2.41, 2.45, NAVY, radius=0.06)
text(s, 10.55, 4.18, 2.0, 0.3, [R("运行性能", 13, PINK, True)])
text(s, 10.55, 4.55, 2.0, 0.4, [R("18.7–22.8 帧/秒", 17, WHITE, True)])
text(s, 10.55, 4.95, 2.0, 0.3, [R("笔记本 GPU，高于录像帧率", 11, LIGHT)])
text(s, 10.55, 5.4, 2.0, 0.4, [R("1,963 项", 17, WHITE, True)])
text(s, 10.55, 5.8, 2.0, 0.3, [R("自动化测试通过", 11, LIGHT)])
notes(s, "两张画面为软件回放导出（v0.29.0，云E29415_1 第 14590 帧、云E29729_2 第 4724 帧），已抹除记录仪烧录文字。"
         "转角按“左正右负”，−23.20° 即右转。距离为单目估计，尚无实测距离误差。"
         "模型：道路分割 SegFormer-b0（困难帧 B2 复核），检测 YOLO11 + ByteTrack，转向为自写的预瞄算法并入实测转向曲率（docs/technical_design.md、bend_steering_v0210.md）。"
         "18.7–22.8 帧/秒：validation_report.md 3.2 节（RTX 5060 Laptop，录像 16 帧/秒）；1,963 项测试：v0.32.5 全量测试日志。")

# ---------------------------------------------------------------- 6 highlights
s = new_slide()
chrome(s, 6, "05  技术亮点", "针对乡村道路逐项攻关，数据来自四段真实录像全片回放")
hl = [("道路识别", "无车道线的山路也能找到中线", "92.3%–97.3%", "四段录像共 76,844 帧|中线通过一致性检查的帧占比"),
      ("相机自标定", "不用标定板，自动求出相机参数", "0.98–1.03", "留出检验的视觉 / GPS 航向斜率|纠正名义视场角造成的约 4 倍误差"),
      ("弯道转向", "转弯建议平稳，像老司机", "50 → 1", "150 个弯道中建议角明显摆动的弯道|反向修正 349 → 115 次"),
      ("行驶走廊", "走廊稳定不丢，转弯也连续", "99.8%–100%", "转弯时显示行驶走廊的帧占比|走廊底边跳动 435–1031 次 → 0"),
      ("障碍物测距", "目标距离连续，不乱跳", "0–0.6 次/千帧", "目标距离突然变大的次数|原为每千帧 2.4–9.6 次"),
      ("车辆接入", "按实验车协议输出控制指令", "129 条 · 0 违规", "协议模拟车辆逐条核对|换挡间隔、取值范围与起步顺序")]
for i, (tag, h, num, d) in enumerate(hl):
    x, y = 0.6 + (i % 3) * 4.127, 1.6 + (i // 3) * 2.35
    box(s, x, y, 3.877, 2.2, TINT, radius=0.06)
    text(s, x + 0.28, y + 0.2, 3.3, 0.25, [R(tag, 12, RED, True)])
    text(s, x + 0.28, y + 0.47, 3.4, 0.35, [R(h, 16, NAVY, True)])
    text(s, x + 0.28, y + 0.88, 3.4, 0.5, [R(num, 26, RED if i == 5 else NAVY, True)])
    text(s, x + 0.28, y + 1.5, 3.4, 0.6, [R(part, 12, INK) for part in d.split("|")])
box(s, 0.6, 6.3, 12.13, 0.52, REDTINT, radius=0.5)
text(s, 0.9, 6.3, 11.6, 0.52, [[R("尚需试跑验证　", 14, RED, True),
                               R("实车接入与指令数值标定 · 相机实测标定与距离真值 · 真实道路上的人工接管频次", 14, INK)]],
     anchor=MID)
notes(s, "各项均为录像回放的工程指标，没有人工标注真值；实车尚未接入。"
         "92.3%–97.3%、76,844 帧：validation_report.md 3.2 节，“正常”只表示通过内部一致性检查。"
         "0.98–1.03（0.977–1.025）与约 4 倍：validation_report.md 3.1 节、self_calibration.md，名义视场角 100° 实为约 31°。"
         "50 → 1、349 → 115：v0.21.0（bend_steering_v0210.md），摆动指标 >1.5，反向指 >10° 的反向，代价是滞后增加约 0.4–0.5 秒。"
         "99.8%–100%、435–1031 → 0：v0.20.0（corridor_fixed_base_v0200.md），其中 1.3%–6.3% 的帧为“路面未确认”。"
         "0–0.6 次/千帧：v0.22.0（range_consistency_v0220.md），数值变化不代表距离更准。"
         "129 条 0 违规：v0.32.0 联调表 21+17+35+5+22+29 条。出处明细："
         "76,844 帧、中线正常 92.3%–97.3%、处理速度 18.7–22.8 帧/秒（RTX 5060 Laptop，含障碍物检测）："
         "01_软件/rural_av_sim/docs/validation_report.md 第 3.2 节。129 条 0 违规 = v0.32.0 联调表 21+17+35+5+22+29 条，"
         "见 07_整理记录/模拟车辆接入_v0.32.0_20261202/说明.md；该版测试 1,817 项通过、1 项预期失败。"
         "留出检验斜率 0.977–1.025：validation_report.md 第 3.1 节。指令数值（油门 185/215、刹车 200、转向换算）未经实车标定。")

# ---------------------------------------------------------------- 6 plan & safety
s = new_slide()
chrome(s, 7, "06  试跑方案", "分三阶段由封闭到开放，安全员全程随车")
phases = [("阶段一", "封闭场地调试", ["相机安装与实测标定", "油门、刹车、转向数值标定", "急停与断链停车反复测试"]),
          ("阶段二", "限定路段低速试跑", ["白天、良好天气、指定路段", "安全员随车，随时人工接管", "全程录像与指令记录留存"]),
          ("阶段三", "固定线路试运行", ["乡镇物流点至村级服务站", "接入云商汇调度与轨迹平台", "定期向主管部门报送数据"])]
for i, (tag, h, items) in enumerate(phases):
    x = 0.6 + i * 4.11
    box(s, x, 1.65, 3.91, 2.4, TINT, radius=0.08)
    text(s, x + 0.28, 1.87, 3.3, 0.3, [R(tag, 13, RED, True)])
    text(s, x + 0.28, 2.17, 3.3, 0.45, [R(h, 18, NAVY, True)])
    text(s, x + 0.28, 2.75, 3.35, 1.2, [R(t, 15, INK) for t in items], bullet=True, space_after=6)
soft = ["链路中断数秒内报警并关闭自动输出，恢复后先停车", "画面无转向建议超过 1 秒即松油门、刹车等待",
        "急停一键急刹并锁定，UDP 下连发三条", "指令越界拒绝发送，转向幅度上限 15"]
org = ["安全员全程随车，可随时接管", "车辆投保，制定应急预案与事故报告流程",
       "限速、时段与路段由主管部门核定", "每日检查车辆与通信链路，记录留档备查"]
box(s, 0.6, 4.3, 5.965, 2.4, NAVY, radius=0.06)
text(s, 0.9, 4.52, 5.4, 0.4, [R("软件已实现的安全机制", 16, WHITE, True)])
text(s, 0.9, 4.98, 5.4, 1.6, [R(t, 15, WHITE) for t in soft], bullet=True, space_after=6)
box(s, 6.765, 4.3, 5.965, 2.4, REDTINT, radius=0.06)
text(s, 7.065, 4.52, 5.4, 0.4, [R("试跑组织保障", 16, RED, True)])
text(s, 7.065, 4.98, 5.4, 1.6, [R(t, 15, INK) for t in org], bullet=True, space_after=6)
notes(s, "左下四条为软件现有功能：v0.32.3 链路中断检测（docs/link_watch_v0323.md）、v0.32.4 车辆输出安全补强"
         "（docs/vehicle_safety_v0324.md：无转向建议 1 秒刹车等待、UDP 急刹连发 3 条、越界指令拒发、链路恢复先停车）、"
         "v0.32.0 转向上限 15。阶段划分与右下组织保障是拟定方案，需老师和申报单位确认后再对外承诺。")

# ---------------------------------------------------------------- 7 requests
s = new_slide()
picture(s, asset("ent_road.jpg"), 0, 0, 13.333, 7.5)
box(s, 0, 0, 13.333, 7.5, NAVY, alpha=0.35)
box(s, 0.6, 0.9, 7.4, 5.75, NAVY, radius=0.04, alpha=0.84)
text(s, 0.95, 1.2, 6, 0.3, [R("07  申请事项", 13, PINK, True)])
text(s, 0.95, 1.5, 6.7, 0.7, [R("恳请支持事项", 32, WHITE, True)], name="Title")
asks = [("批准开展低速无人配送物流车试跑", "拟在楚雄州双柏县指定乡村道路实施，具体路线共同选定"),
        ("协调相关部门明确试跑要求", "公安交管、交通运输等部门明确试跑路段、时段与安全要求"),
        ("全过程接受监督", "试跑期间定期报送运行数据，接受主管部门监督检查")]
for i, (h, d) in enumerate(asks):
    y = 2.5 + i * 1.05
    badge(s, 0.95, y, 0.5, str(i + 1))
    text(s, 1.65, y - 0.04, 6.0, 0.4, [R(h, 17, WHITE, True)])
    text(s, 1.65, y + 0.36, 6.0, 0.4, [R(d, 14, LIGHT)])
box(s, 0.95, 5.8, 1.05, 0.6, WHITE, radius=0.12)
s.shapes.add_picture(asset("ent_logo.png"), Inches(1.03), Inches(5.85), Inches(0.89))
text(s, 2.2, 5.8, 5.5, 0.3, [R("云南云商汇网络科技有限公司", 15, WHITE, True)])
text(s, 2.2, 6.12, 5.5, 0.3, [R("www.yunshow.com", 13, LIGHT)])
notes(s, "背景为《云商汇简介》末页乡村公路图（第 13 页）。试跑地点“双柏县”是推断：录像烧录的 GPS 约 24.68°N、101.65–101.78°E，"
         "位于楚雄州双柏县一带，且双柏县是云商汇已落地县之一；确认后去掉“（拟）”，或改成实际申请的县和路段。")

prs.save(OUT)
print("saved", OUT)
