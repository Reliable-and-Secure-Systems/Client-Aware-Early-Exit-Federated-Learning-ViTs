from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

BG_DARK    = RGBColor(0x0F, 0x17, 0x2A)
BG_CARD    = RGBColor(0x1E, 0x29, 0x3B)
ACCENT_1   = RGBColor(0x63, 0x66, 0xF1)
ACCENT_2   = RGBColor(0xEC, 0x48, 0x99)
ACCENT_3   = RGBColor(0x10, 0xB9, 0x81)
TEXT_WHITE  = RGBColor(0xF9, 0xFA, 0xFB)
TEXT_MUTED  = RGBColor(0x9C, 0xA3, 0xAF)
CODE_BG    = RGBColor(0x11, 0x18, 0x27)
CODE_TEXT   = RGBColor(0xE2, 0xE8, 0xF0)
YELLOW     = RGBColor(0xFB, 0xBF, 0x24)
BLUE_LIGHT = RGBColor(0x60, 0xA5, 0xFA)
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)

FARSI_FONT = 'Tahoma'
CODE_FONT  = 'Consolas'

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def make_rtl(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set('rtl', '1')


def add_shape(slide, left, top, width, height, fill_color, border_color=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    return shape


def add_text_box(slide, left, top, width, height):
    return slide.shapes.add_textbox(left, top, width, height)


def set_text(tf, text, size=18, color=TEXT_WHITE, bold=False, alignment=PP_ALIGN.RIGHT, font_name=FARSI_FONT, rtl=True):
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = alignment
    if rtl:
        make_rtl(p)
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font_name
    return p


def add_paragraph(tf, text, size=16, color=TEXT_WHITE, bold=False, alignment=PP_ALIGN.RIGHT, font_name=FARSI_FONT, space_before=Pt(6), space_after=Pt(4), rtl=True):
    p = tf.add_paragraph()
    p.alignment = alignment
    p.space_before = space_before
    p.space_after = space_after
    if rtl:
        make_rtl(p)
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font_name
    return p


def add_code_block(slide, left, top, width, height, code_text, font_size=11):
    shape = add_shape(slide, left, top, width, height, CODE_BG, RGBColor(0x33, 0x44, 0x55))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(12)
    tf.margin_right = Pt(12)
    tf.margin_top = Pt(8)
    tf.margin_bottom = Pt(8)
    set_text(tf, code_text, size=font_size, color=CODE_TEXT, font_name=CODE_FONT, alignment=PP_ALIGN.LEFT, rtl=False)
    return shape


def slide_title(slide, title, subtitle=None):
    tb = add_text_box(slide, Inches(0.8), Inches(0.4), Inches(11.5), Inches(0.9))
    set_text(tb.text_frame, title, size=32, color=ACCENT_1, bold=True, alignment=PP_ALIGN.RIGHT)
    if subtitle:
        add_paragraph(tb.text_frame, subtitle, size=16, color=TEXT_MUTED, alignment=PP_ALIGN.RIGHT)


def add_dual_run_paragraph(tf, label, desc, label_color=ACCENT_3, desc_color=TEXT_WHITE, label_size=17, desc_size=16):
    add_paragraph(tf, "", size=4, color=TEXT_WHITE)
    p = tf.add_paragraph()
    p.alignment = PP_ALIGN.RIGHT
    make_rtl(p)
    p.space_before = Pt(4)
    p.space_after = Pt(2)
    r1 = p.add_run()
    r1.text = label + " "
    r1.font.size = Pt(label_size)
    r1.font.color.rgb = label_color
    r1.font.bold = True
    r1.font.name = FARSI_FONT
    r2 = p.add_run()
    r2.text = desc
    r2.font.size = Pt(desc_size)
    r2.font.color.rgb = desc_color
    r2.font.name = FARSI_FONT
    return p


# ═══════════════════════════════════════════════════════════════
# اسلاید ۱ — عنوان
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)

add_shape(sl, Inches(2), Inches(1.5), Inches(9.3), Inches(4.5), BG_CARD, RGBColor(0x33, 0x44, 0x55))

tb = add_text_box(sl, Inches(2.5), Inches(2), Inches(8.3), Inches(1.2))
set_text(tb.text_frame, "یادگیری فدراتیو + ViT با خروج زودهنگام", size=38, color=ACCENT_1, bold=True, alignment=PP_ALIGN.CENTER)

tb = add_text_box(sl, Inches(2.5), Inches(3.3), Inches(8.3), Inches(0.8))
set_text(tb.text_frame, "توضیح کامل و ریز‌به‌ریز تمام کدها", size=24, color=ACCENT_2, alignment=PP_ALIGN.CENTER)

tb = add_text_box(sl, Inches(2.5), Inches(4.3), Inches(8.3), Inches(1))
set_text(tb.text_frame, "Vision Transformer با ۶ خروج زودهنگام  •  الگوریتم FedAvg  •  دیتاست CIFAR-10", size=16, color=TEXT_MUTED, alignment=PP_ALIGN.CENTER)

tb = add_text_box(sl, Inches(2.5), Inches(5.1), Inches(8.3), Inches(0.5))
set_text(tb.text_frame, "سحر  |  اسفند ۱۴۰۴", size=14, color=TEXT_MUTED, alignment=PP_ALIGN.CENTER)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۲ — این پروژه چیست؟
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "این پروژه چیست؟")

tb = add_text_box(sl, Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "این پروژه ترکیب دو مفهوم پیشرفته است:", size=20, color=TEXT_WHITE, bold=True)

add_dual_run_paragraph(tf,
    "۱. یادگیری فدراتیو (Federated Learning):",
    "چند کلاینت بدون اشتراک‌گذاری داده خام، یک مدل مشترک را آموزش می‌دهند. هر کلاینت به صورت محلی آموزش می‌بیند، سپس سرور وزن‌ها را میانگین‌گیری می‌کند (FedAvg).")

add_dual_run_paragraph(tf,
    "۲. ویژن ترنسفورمر (ViT) با خروج زودهنگام:",
    "به جای CNN معمولی، از مدل مبتنی بر ترنسفورمر استفاده شده. نوآوری اصلی: ۶ نقطه خروج که به تصاویر «آسان» اجازه می‌دهد لایه‌های سنگین‌تر را رد کنند.")

add_dual_run_paragraph(tf,
    "دیتاست:",
    "CIFAR-10 — شامل ۶۰,۰۰۰ تصویر در ۱۰ کلاس (هواپیما، ماشین، پرنده، گربه، آهو، سگ، قورباغه، اسب، کشتی، کامیون).")

add_dual_run_paragraph(tf,
    "هدف:",
    "آموزش مشارکتی بین ۵ کلاینت و دستیابی به دقت بالا روی CIFAR-10، همزمان با صرفه‌جویی در محاسبات از طریق خروج زودهنگام.")


# ═══════════════════════════════════════════════════════════════
# اسلاید ۳ — ساختار فایل‌ها
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "ساختار فایل‌های پروژه")

files_info = [
    ("main.py", "هماهنگ‌کننده — شروع آموزش، هماهنگی راندها، ثبت نتایج", "۲۵۸ خط"),
    ("models/vit.py", "مدل ViT — بلاک‌های ترنسفورمر، هدهای خروج زودهنگام، استنتاج تطبیقی", "۱۴۵ خط"),
    ("src/client.py", "کلاس کلاینت — آموزش محلی، ارزیابی، آمار", "۱۳۲ خط"),
    ("src/server.py", "کلاس سرور — تجمیع FedAvg، ارزیابی سراسری", "۱۲۷ خط"),
    ("data/partition.py", "بارگذاری داده (CIFAR-10) و تقسیم‌بندی IID/Non-IID", "۱۱۲ خط"),
    ("requirements.txt", "وابستگی‌ها: torch, torchvision, numpy, matplotlib, tqdm", "۶ خط"),
]

y = Inches(1.6)
for fname, desc, lines in files_info:
    add_shape(sl, Inches(0.8), y, Inches(11.5), Inches(0.75), BG_CARD, RGBColor(0x33, 0x44, 0x55))
    tb = add_text_box(sl, Inches(9.5), y + Pt(4), Inches(2.7), Inches(0.65))
    set_text(tb.text_frame, fname, size=16, color=YELLOW, bold=True, font_name=CODE_FONT, alignment=PP_ALIGN.RIGHT, rtl=False)
    tb = add_text_box(sl, Inches(2.5), y + Pt(4), Inches(6.8), Inches(0.65))
    set_text(tb.text_frame, desc, size=14, color=TEXT_WHITE, alignment=PP_ALIGN.RIGHT)
    tb = add_text_box(sl, Inches(0.9), y + Pt(4), Inches(1.3), Inches(0.65))
    set_text(tb.text_frame, lines, size=12, color=TEXT_MUTED, alignment=PP_ALIGN.LEFT, rtl=False)
    y += Inches(0.85)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۴ — تنظیمات و هایپرپارامترها
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "تنظیمات و هایپرپارامترها", "محل دقیق هر کانفیگ در کد")

# سمت راست: main.py
add_shape(sl, Inches(6.8), Inches(1.6), Inches(6), Inches(5.4), BG_CARD, RGBColor(0x33, 0x44, 0x55))
tb = add_text_box(sl, Inches(7.0), Inches(1.7), Inches(5.5), Inches(0.5))
set_text(tb.text_frame, "main.py — آرگومان‌های خط فرمان (خطوط ۱۲ تا ۲۷)", size=14, color=ACCENT_2, bold=True)

configs_main = [
    ("--rounds", "20", "تعداد راندهای سراسری"),
    ("--num_users", "5", "تعداد کلاینت‌ها"),
    ("--frac", "1.0", "نسبت مشارکت کلاینت‌ها"),
    ("--epochs", "5", "تعداد epoch محلی"),
    ("--local_bs", "128", "اندازه بَچ"),
    ("--lr", "0.1", "نرخ یادگیری اولیه"),
    ("--lr_decay", "0.98", "کاهش نرخ یادگیری هر راند"),
    ("--momentum", "0.9", "مومنتوم SGD"),
    ("--weight_decay", "5e-4", "تنظیم وزن (L2)"),
    ("--iid / --non_iid", "IID", "نوع توزیع داده"),
    ("--seed", "42", "بذر تصادفی"),
]
y_off = Inches(2.3)
for arg, default, desc in configs_main:
    tb = add_text_box(sl, Inches(7.0), y_off, Inches(5.5), Inches(0.35))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    make_rtl(p)
    r3 = p.add_run()
    r3.text = desc + "   "
    r3.font.size = Pt(11)
    r3.font.color.rgb = TEXT_MUTED
    r3.font.name = FARSI_FONT
    r2 = p.add_run()
    r2.text = f"{default} = "
    r2.font.size = Pt(11)
    r2.font.color.rgb = ACCENT_3
    r2.font.name = CODE_FONT
    r1 = p.add_run()
    r1.text = f"{arg}"
    r1.font.size = Pt(11)
    r1.font.color.rgb = YELLOW
    r1.font.bold = True
    r1.font.name = CODE_FONT
    y_off += Inches(0.29)

# سمت چپ: vit.py
add_shape(sl, Inches(0.5), Inches(1.6), Inches(6), Inches(5.4), BG_CARD, RGBColor(0x33, 0x44, 0x55))
tb = add_text_box(sl, Inches(0.7), Inches(1.7), Inches(5.5), Inches(0.5))
set_text(tb.text_frame, "models/vit.py — تنظیمات مدل (خطوط ۵ تا ۱۲)", size=14, color=ACCENT_2, bold=True)

configs_vit = [
    ("EMBED_DIM", "192", "بُعد بردارهای امبدینگ ترنسفورمر"),
    ("NUM_HEADS", "3", "تعداد سرهای اتنشن"),
    ("MLP_RATIO", "4.0", "ضریب لایه مخفی MLP"),
    ("DROPOUT", "0.1", "نرخ دراپ‌اوت"),
    ("PATCH_SIZE", "4", "اندازه پچ (۳۲÷۴ = ۸×۸ = ۶۴ پچ)"),
    ("DEPTH", "6", "تعداد بلاک‌های ترنسفورمر"),
    ("EXIT_THRESHOLD", "0.6", "آستانه اطمینان برای خروج زودهنگام"),
]
y_off = Inches(2.3)
for arg, val, desc in configs_vit:
    tb = add_text_box(sl, Inches(0.7), y_off, Inches(5.5), Inches(0.35))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    make_rtl(p)
    r1 = p.add_run()
    r1.text = f"{arg}"
    r1.font.size = Pt(13)
    r1.font.color.rgb = YELLOW
    r1.font.bold = True
    r1.font.name = CODE_FONT
    r2 = p.add_run()
    r2.text = f"  = {val}"
    r2.font.size = Pt(13)
    r2.font.color.rgb = ACCENT_3
    r2.font.name = CODE_FONT
    y_off += Inches(0.30)
    tb = add_text_box(sl, Inches(0.9), y_off, Inches(5.2), Inches(0.3))
    set_text(tb.text_frame, desc, size=12, color=TEXT_MUTED)
    y_off += Inches(0.30)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۵ — معماری مدل ViT
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "معماری مدل ViT", "models/vit.py — شرح کامل مدل")

# نمودار سمت راست
components = [
    ("تصویر ورودی (۳×۳۲×۳۲)", ACCENT_1),
    ("↑  امبدینگ پچ با Conv2d", RGBColor(0x4F, 0x46, 0xE5)),
    ("↑  توکن CLS + امبدینگ موقعیتی", RGBColor(0x4F, 0x46, 0xE5)),
    ("↑  بلاک ترنسفورمر ۱  ←  هد خروج ۱", ACCENT_2),
    ("↑  بلاک ترنسفورمر ۲  ←  هد خروج ۲", ACCENT_2),
    ("↑  بلاک ترنسفورمر ۳  ←  هد خروج ۳", ACCENT_2),
    ("↑  بلاک ترنسفورمر ۴  ←  هد خروج ۴", ACCENT_2),
    ("↑  بلاک ترنسفورمر ۵  ←  هد خروج ۵", ACCENT_2),
    ("↑  بلاک ترنسفورمر ۶  ←  هد خروج ۶", ACCENT_2),
    ("خروجی: ۶ مجموعه logits (هرکدام ۱۰ کلاس)", ACCENT_3),
]
y = Inches(1.6)
for label, color in components:
    add_shape(sl, Inches(7), y, Inches(5.8), Inches(0.48), BG_CARD, color)
    tb = add_text_box(sl, Inches(7.2), y + Pt(2), Inches(5.5), Inches(0.45))
    set_text(tb.text_frame, label, size=13, color=color, bold=True, alignment=PP_ALIGN.CENTER)
    y += Inches(0.53)

# توضیحات سمت چپ
tb = add_text_box(sl, Inches(0.5), Inches(1.6), Inches(6.2), Inches(5.5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "مدل ViT مرحله به مرحله چطور کار می‌کند:", size=17, color=ACCENT_3, bold=True)

steps = [
    "۱. PatchEmbedding (خط ۱۴-۲۰): یک Conv2d تصویر ۳۲×۳۲ رو به ۶۴ پچ ۴×۴ تقسیم می‌کنه و هر پچ رو به بردار ۱۹۲ بُعدی تبدیل می‌کنه.",
    "۲. توکن CLS (خط ۷۴): یک توکن قابل یادگیری که به ابتدای دنباله اضافه میشه. خروجی این توکن نماینده کل تصویر است.",
    "۳. امبدینگ موقعیتی (خط ۷۵): به هر پچ اضافه میشه تا مدل بدونه هر پچ کجای تصویر بوده.",
    "۴. ۶ بلاک ترنسفورمر (خط ۷۶): هر بلاک شامل اتنشن چندسره + MLP + نرمال‌سازی لایه + اتصال باقی‌مانده.",
    "۵. ۶ هد خروج (خط ۷۷): بعد از هر بلاک، یک هد کوچک (LayerNorm + Linear) احتمال ۱۰ کلاس رو پیش‌بینی می‌کنه.",
    "۶. تابع forward() همه ۶ خروجی رو برمی‌گردونه.",
]
for step in steps:
    add_paragraph(tf, step, size=13, color=TEXT_WHITE, space_before=Pt(10))


# ═══════════════════════════════════════════════════════════════
# اسلاید ۶ — جزئیات بلاک ترنسفورمر
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "درون بلاک ترنسفورمر", "models/vit.py خطوط ۲۲ تا ۵۹")

# راست: اتنشن
add_shape(sl, Inches(6.8), Inches(1.6), Inches(6), Inches(5.3), BG_CARD, ACCENT_1)
tb = add_text_box(sl, Inches(7.0), Inches(1.7), Inches(5.6), Inches(0.5))
set_text(tb.text_frame, "اتنشن چندسره (Self-Attention) — خطوط ۲۲ تا ۳۶", size=15, color=ACCENT_1, bold=True)

tb = add_text_box(sl, Inches(7.0), Inches(2.3), Inches(5.6), Inches(1.5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "اتنشن در این کد چطور کار می‌کنه:", size=14, color=ACCENT_3, bold=True)
attn_steps = [
    "• یک لایه Linear ورودی رو به Q، K، V تبدیل می‌کنه (۱۹۲ → ۵۷۶)",
    "• به ۳ سر اتنشن تقسیم میشه (هر سر ۶۴ بُعد)",
    "• ضرب نقطه‌ای مقیاس‌شده: attn = (Q × K^T) / √۶۴",
    "• سافت‌مکس → جمع وزنی V → پروجکشن نهایی",
]
for step in attn_steps:
    add_paragraph(tf, step, size=12, color=TEXT_WHITE, space_before=Pt(6))

add_code_block(sl, Inches(7.0), Inches(4.6), Inches(5.6), Inches(2.0),
    "# Attention forward (line 29-36)\nB, N, C = x.shape  # B=batch, N=65, C=192\nqkv = self.qkv(x).reshape(B,N,3,3,64)\nq, k, v = qkv.unbind(0)\nattn = (q @ k.T) * (64 ** -0.5)\nx = (attn.softmax(-1) @ v)", font_size=10)

# چپ: MLP + TransformerBlock
add_shape(sl, Inches(0.5), Inches(1.6), Inches(6), Inches(2.3), BG_CARD, ACCENT_2)
tb = add_text_box(sl, Inches(0.7), Inches(1.7), Inches(5.6), Inches(0.4))
set_text(tb.text_frame, "بلاک MLP — خطوط ۳۸ تا ۴۷", size=15, color=ACCENT_2, bold=True)

tb = add_text_box(sl, Inches(0.7), Inches(2.2), Inches(5.6), Inches(1.5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "Linear(192→768) → GELU → Dropout → Linear(768→192)", size=13, color=TEXT_WHITE, alignment=PP_ALIGN.LEFT, rtl=False)
add_paragraph(tf, "MLP_RATIO = 4.0 یعنی لایه مخفی ۴ برابر ابعاد امبدینگ", size=13, color=TEXT_WHITE)
add_paragraph(tf, "فعال‌ساز GELU — هموارتر از ReLU، استاندارد در ترنسفورمرها", size=13, color=TEXT_WHITE)

add_shape(sl, Inches(0.5), Inches(4.2), Inches(6), Inches(2.7), BG_CARD, ACCENT_3)
tb = add_text_box(sl, Inches(0.7), Inches(4.3), Inches(5.6), Inches(0.4))
set_text(tb.text_frame, "TransformerBlock — خطوط ۴۹ تا ۵۹", size=15, color=ACCENT_3, bold=True)

add_code_block(sl, Inches(0.7), Inches(4.8), Inches(5.6), Inches(1.8),
    "# TransformerBlock forward:\ndef forward(self, x):\n    # Pre-norm + Attention + Residual\n    x = x + self.attn(self.norm1(x))\n    # Pre-norm + MLP + Residual\n    x = x + self.mlp(self.norm2(x))\n    return x", font_size=11)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۷ — مکانیزم خروج زودهنگام
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "مکانیزم خروج زودهنگام (Early Exit)", "models/vit.py خطوط ۶۱ تا ۱۲۹ — نوآوری اصلی پروژه")

# راست: ExitHead
add_shape(sl, Inches(6.8), Inches(1.6), Inches(6), Inches(2), BG_CARD, ACCENT_2)
tb = add_text_box(sl, Inches(7.0), Inches(1.7), Inches(5.6), Inches(0.4))
set_text(tb.text_frame, "کلاس ExitHead — خطوط ۶۱ تا ۶۶", size=15, color=ACCENT_2, bold=True)

tb = add_text_box(sl, Inches(7.0), Inches(2.2), Inches(5.6), Inches(1.2))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "هر هد خروج شامل: LayerNorm(192) → Linear(192, 10)", size=14, color=TEXT_WHITE)
add_paragraph(tf, "توکن CLS رو می‌گیره (x[:, 0]) و ۱۰ کلاس رو پیش‌بینی می‌کنه.", size=14, color=TEXT_WHITE)
add_paragraph(tf, "۶ هد خروج یکسان — یکی بعد از هر بلاک ترنسفورمر.", size=14, color=YELLOW, bold=True)

# راست: forward_adaptive
add_shape(sl, Inches(6.8), Inches(3.9), Inches(6), Inches(3.2), BG_CARD, ACCENT_3)
tb = add_text_box(sl, Inches(7.0), Inches(4.0), Inches(5.6), Inches(0.4))
set_text(tb.text_frame, "()forward_adaptive — استنتاج تطبیقی (خطوط ۹۲-۱۲۹)", size=14, color=ACCENT_3, bold=True)

tb = add_text_box(sl, Inches(7.0), Inches(4.5), Inches(5.6), Inches(2.4))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "الگوریتم:", size=14, color=YELLOW, bold=True)
adaptive_steps = [
    "۱. برای هر بلاک ترنسفورمر i (از ۱ تا ۶):",
    "۲.   بلاک رو اجرا کن ← logits از ExitHead_i بگیر",
    "۳.   احتمالات softmax رو حساب کن",
    "۴.   اگر بیشترین احتمال > ۰.۶ (آستانه) و هنوز تمام نشده:",
    "۵.     ← این logits رو به عنوان جواب نهایی ذخیره کن",
    "۶.     ← شماره خروج i رو ثبت کن",
    "۷. اگر تصویری هرگز از آستانه رد نشد ← خروجی بلاک ۶",
]
for step in adaptive_steps:
    add_paragraph(tf, step, size=12, color=TEXT_WHITE, space_before=Pt(4))

# چپ: کد
add_code_block(sl, Inches(0.5), Inches(1.6), Inches(6), Inches(5.5),
    "# forward_adaptive (line 92-129)\ndef forward_adaptive(self, x, threshold=0.6):\n    B = x.shape[0]\n    x = self.patch_embed(x)\n    x = torch.cat([cls_token, x], dim=1)\n    x = x + self.pos_embed\n\n    finished = torch.zeros(B, dtype=torch.bool)\n    final_logits = torch.zeros(B, 10)\n    exit_indices = torch.full((B,), 5)\n\n    for i, block in enumerate(self.blocks):\n        x = block(x)\n        logits = self.exit_heads[i](x)\n\n        probs = F.softmax(logits, dim=-1)\n        max_conf, _ = probs.max(dim=-1)\n\n        # Confident & not finished -> EXIT!\n        mask = (max_conf > threshold) & (~finished)\n        if mask.any():\n            final_logits[mask] = logits[mask]\n            exit_indices[mask] = i\n            finished[mask] = True\n\n        if finished.all():\n            break  # All done!\n\n    # Fallback: use last exit\n    if not finished.all():\n        final_logits[~finished] = logits[~finished]\n\n    return final_logits, exit_indices", font_size=10)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۸ — تابع خطای EarlyExitLoss
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "تابع خطا — EarlyExitLoss", "models/vit.py خطوط ۱۳۱ تا ۱۴۱")

# راست: توضیح
add_shape(sl, Inches(6.5), Inches(1.6), Inches(6.3), Inches(5.3), BG_CARD, RGBColor(0x33, 0x44, 0x55))
tb = add_text_box(sl, Inches(6.7), Inches(1.7), Inches(5.9), Inches(5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "چرا تابع خطای سفارشی؟", size=18, color=ACCENT_2, bold=True)
add_paragraph(tf, "ما ۶ نقطه خروج داریم که هرکدام پیش‌بینی تولید می‌کنند. می‌خواهیم همه خروجی‌ها یاد بگیرند، نه فقط آخری.", size=15, color=TEXT_WHITE, space_before=Pt(14))
add_paragraph(tf, "", size=8, color=TEXT_WHITE)
add_paragraph(tf, "فرمول خطای وزنی:", size=16, color=ACCENT_3, bold=True)
add_paragraph(tf, "Total Loss = Σ (weight_i × CrossEntropy(exit_i, labels))", size=14, color=YELLOW, bold=True, font_name=CODE_FONT, alignment=PP_ALIGN.LEFT, rtl=False, space_before=Pt(10))
add_paragraph(tf, "", size=8, color=TEXT_WHITE)
add_paragraph(tf, "استراتژی وزن‌دهی خطی:", size=16, color=ACCENT_3, bold=True)
add_paragraph(tf, "خروج ۱: وزن = ۱/۲۱ ≈ ۰.۰۴۸  (کم‌اهمیت‌ترین)", size=13, color=TEXT_WHITE, space_before=Pt(6))
add_paragraph(tf, "خروج ۲: وزن = ۲/۲۱ ≈ ۰.۰۹۵", size=13, color=TEXT_WHITE, space_before=Pt(4))
add_paragraph(tf, "خروج ۳: وزن = ۳/۲۱ ≈ ۰.۱۴۳", size=13, color=TEXT_WHITE, space_before=Pt(4))
add_paragraph(tf, "خروج ۴: وزن = ۴/۲۱ ≈ ۰.۱۹۰", size=13, color=TEXT_WHITE, space_before=Pt(4))
add_paragraph(tf, "خروج ۵: وزن = ۵/۲۱ ≈ ۰.۲۳۸", size=13, color=TEXT_WHITE, space_before=Pt(4))
add_paragraph(tf, "خروج ۶: وزن = ۶/۲۱ ≈ ۰.۲۸۶  (مهم‌ترین)", size=13, color=YELLOW, bold=True, space_before=Pt(4))
add_paragraph(tf, "", size=6, color=TEXT_WHITE)
add_paragraph(tf, "Label Smoothing = 0.1 برای جلوگیری از اطمینان بیش از حد مدل استفاده شده.", size=13, color=TEXT_MUTED, space_before=Pt(8))

# چپ: کد
add_code_block(sl, Inches(0.5), Inches(1.6), Inches(5.7), Inches(3),
    "# EarlyExitLoss (line 131-141)\nclass EarlyExitLoss(nn.Module):\n    def __init__(self, depth=6):\n        super().__init__()\n        self.criterion = nn.CrossEntropyLoss(\n            label_smoothing=0.1\n        )\n        # Linear weights: later = more important\n        # sum(1..6) = 21\n        self.weights = [\n            (i+1) / sum(range(1, depth+1))\n            for i in range(depth)\n        ]\n\n    def forward(self, all_exits, labels):\n        total = 0\n        for i, logits in enumerate(all_exits):\n            total += self.weights[i] *\\\n                self.criterion(logits, labels)\n        return total", font_size=11)

# چپ پایین: دلیل
add_shape(sl, Inches(0.5), Inches(4.9), Inches(5.7), Inches(2), BG_CARD, ACCENT_3)
tb = add_text_box(sl, Inches(0.7), Inches(5.0), Inches(5.3), Inches(1.8))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "چرا وزن‌دهی خطی؟", size=15, color=ACCENT_3, bold=True)
add_paragraph(tf, "خروجی‌های بعدی ویژگی‌های پردازش‌شده‌تری می‌بینند، پس باید دقیق‌تر باشند. وزن بیشتر به آن‌ها اولویت دقت نهایی را بالا می‌بره و همزمان خروجی‌های اولیه هم آموزش می‌بینند.", size=13, color=TEXT_WHITE, space_before=Pt(8))


# ═══════════════════════════════════════════════════════════════
# اسلاید ۹ — کلاینت
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "کلاینت — آموزش محلی", "src/client.py — هر کلاینت چه کاری انجام می‌دهد")

# راست: مراحل
add_shape(sl, Inches(6.5), Inches(1.6), Inches(6.3), Inches(5.3), BG_CARD, RGBColor(0x33, 0x44, 0x55))
tb = add_text_box(sl, Inches(6.7), Inches(1.7), Inches(5.9), Inches(0.4))
set_text(tb.text_frame, "متد ()train — خطوط ۱۹ تا ۷۵", size=16, color=ACCENT_2, bold=True)

tb = add_text_box(sl, Inches(6.7), Inches(2.2), Inches(5.9), Inches(4.5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "مراحل آموزش:", size=15, color=ACCENT_3, bold=True)
train_steps = [
    "۱. ساخت مدل ViT جدید و بارگذاری وزن‌های سراسری از سرور",
    "۲. بهینه‌ساز: AdamW (نرخ یادگیری تطبیقی + تنظیم وزن)",
    "۳. تابع خطا: EarlyExitLoss (جمع وزنی ۶ خروج)",
    "۴. برای هر epoch و هر بَچ:",
    "     ← اجرای مدل: دریافت ۶ خروجی",
    "     ← محاسبه خطای وزنی روی همه خروجی‌ها",
    "     ← پس‌انتشار + برش گرادیان (max_norm=10)",
    "     ← بروزرسانی وزن‌ها",
    "۵. گزارش دقت با استفاده از آخرین خروجی (outputs[-1])",
    "۶. بازگشت: وزن‌های جدید، میانگین خطا، میانگین دقت",
]
for step in train_steps:
    add_paragraph(tf, step, size=12, color=TEXT_WHITE, space_before=Pt(5))

# چپ: کد
add_code_block(sl, Inches(0.5), Inches(1.6), Inches(5.7), Inches(3.2),
    "# Client.train() key parts:\nmodel = get_vit_cifar().to(device).train()\nmodel.load_state_dict(global_weights)\n\noptimizer = optim.AdamW(\n    model.parameters(),\n    lr=lr, weight_decay=5e-4\n)\ncriterion = EarlyExitLoss()\n\nfor images, labels in trainloader:\n    outputs = model(images)  # 6 exits\n    loss = criterion(outputs, labels)\n    loss.backward()\n    clip_grad_norm_(model.parameters(), 10.0)\n    optimizer.step()", font_size=11)

add_shape(sl, Inches(0.5), Inches(5.1), Inches(5.7), Inches(1.8), BG_CARD, ACCENT_3)
tb = add_text_box(sl, Inches(0.7), Inches(5.2), Inches(5.3), Inches(1.5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "متد ()evaluate — خطوط ۷۷ تا ۱۱۴", size=15, color=ACCENT_3, bold=True)
add_paragraph(tf, "از آخرین خروجی (outputs[-1]) برای گزارش دقت استفاده می‌کنه.", size=13, color=TEXT_WHITE, space_before=Pt(6))
add_paragraph(tf, "همچنین توابع ()get_class_distribution و ()get_stats برای تحلیل هر کلاینت موجوده.", size=13, color=TEXT_WHITE)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۱۰ — سرور
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "سرور — تجمیع FedAvg", "src/server.py — هماهنگی سراسری")

# راست: توضیح
add_shape(sl, Inches(6.5), Inches(1.6), Inches(6.3), Inches(3), BG_CARD, RGBColor(0x33, 0x44, 0x55))
tb = add_text_box(sl, Inches(6.7), Inches(1.7), Inches(5.9), Inches(0.4))
set_text(tb.text_frame, "متد ()aggregate — FedAvg (خطوط ۱۵ تا ۳۴)", size=15, color=ACCENT_2, bold=True)

tb = add_text_box(sl, Inches(6.7), Inches(2.2), Inches(5.9), Inches(2.2))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "فرمول میانگین فدراتیو:", size=15, color=ACCENT_3, bold=True)
add_paragraph(tf, "w_global = Σ (n_i / n_total) × w_i", size=16, color=YELLOW, bold=True, font_name=CODE_FONT, alignment=PP_ALIGN.LEFT, rtl=False, space_before=Pt(10))
add_paragraph(tf, "", size=6, color=TEXT_WHITE)
add_paragraph(tf, "• وزن هر کلاینت متناسب با تعداد داده‌هایش است", size=13, color=TEXT_WHITE)
add_paragraph(tf, "• کلاینت‌های با داده بیشتر تأثیر بیشتری دارند", size=13, color=TEXT_WHITE)
add_paragraph(tf, "• نتیجه در self.global_model ذخیره می‌شه", size=13, color=TEXT_WHITE)

# راست پایین: ارزیابی
add_shape(sl, Inches(6.5), Inches(4.9), Inches(6.3), Inches(2), BG_CARD, ACCENT_3)
tb = add_text_box(sl, Inches(6.7), Inches(5.0), Inches(5.9), Inches(1.8))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "متد ()evaluate — خطوط ۳۶ تا ۹۸", size=15, color=ACCENT_3, bold=True)
add_paragraph(tf, "• آزمایش مدل سراسری روی داده تست", size=13, color=TEXT_WHITE, space_before=Pt(6))
add_paragraph(tf, "• ردیابی دقت هر کلاس (هر ۱۰ کلاس CIFAR به‌صورت جداگانه)", size=13, color=TEXT_WHITE)
add_paragraph(tf, "• نمایش توزیع خروجی (چند تصویر از هر خروج استفاده کردند)", size=13, color=TEXT_WHITE)

# چپ: کد
add_code_block(sl, Inches(0.5), Inches(1.6), Inches(5.7), Inches(3.2),
    "# Server.aggregate() - FedAvg\ndef aggregate(self, client_weights, sizes):\n    total = sum(sizes)\n    avg = deepcopy(client_weights[0])\n\n    for key in avg:\n        avg[key] = torch.zeros_like(avg[key])\n\n    for weights, size in zip(client_weights, sizes):\n        ratio = size / total\n        for key in weights:\n            avg[key] += weights[key] * ratio\n\n    self.global_model.load_state_dict(avg)\n    return avg", font_size=11)

add_code_block(sl, Inches(0.5), Inches(5.1), Inches(5.7), Inches(1.8),
    "# Per-class accuracy tracking:\nclass_names = ['airplane', 'automobile', 'bird',\n  'cat', 'deer', 'dog', 'frog',\n  'horse', 'ship', 'truck']\n# + exit distribution per inference", font_size=11)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۱۱ — تقسیم‌بندی داده
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "بارگذاری و تقسیم‌بندی داده", "data/partition.py — تفاوت IID و Non-IID")

# راست: IID
add_shape(sl, Inches(6.8), Inches(1.6), Inches(6), Inches(2.5), BG_CARD, ACCENT_1)
tb = add_text_box(sl, Inches(7.0), Inches(1.7), Inches(5.6), Inches(0.4))
set_text(tb.text_frame, "تقسیم‌بندی IID (پیش‌فرض)", size=16, color=ACCENT_1, bold=True)

tb = add_text_box(sl, Inches(7.0), Inches(2.2), Inches(5.6), Inches(1.7))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "• ۵۰,۰۰۰ تصویر آموزشی به صورت تصادفی مخلوط می‌شوند", size=14, color=TEXT_WHITE)
add_paragraph(tf, "• به ۵ بخش مساوی تقسیم می‌شوند (هر کلاینت ۱۰,۰۰۰ تصویر)", size=14, color=TEXT_WHITE)
add_paragraph(tf, "• هر کلاینت توزیع کلاس تقریباً یکسانی داره", size=14, color=TEXT_WHITE)
add_paragraph(tf, "• این سناریوی «آسان» برای یادگیری فدراتیو است", size=14, color=ACCENT_3, bold=True)

# راست: Non-IID
add_shape(sl, Inches(6.8), Inches(4.4), Inches(6), Inches(2.7), BG_CARD, ACCENT_2)
tb = add_text_box(sl, Inches(7.0), Inches(4.5), Inches(5.6), Inches(0.4))
set_text(tb.text_frame, "تقسیم‌بندی Non-IID (با فلگ --non_iid)", size=16, color=ACCENT_2, bold=True)

tb = add_text_box(sl, Inches(7.0), Inches(5.0), Inches(5.6), Inches(2))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "• هر کلاینت فقط داده از ۲ کلاس دریافت می‌کنه", size=14, color=TEXT_WHITE)
add_paragraph(tf, "• عدم تعادل کلاس ایجاد می‌شه (سناریوی واقع‌گرایانه)", size=14, color=TEXT_WHITE)
add_paragraph(tf, "• همگرایی خیلی سخت‌تر میشه", size=14, color=TEXT_WHITE)
add_paragraph(tf, "• مقاومت الگوریتم رو آزمایش می‌کنه", size=14, color=YELLOW, bold=True)

# چپ: augmentation + code
add_shape(sl, Inches(0.5), Inches(1.6), Inches(6), Inches(2.3), BG_CARD, ACCENT_3)
tb = add_text_box(sl, Inches(0.7), Inches(1.7), Inches(5.6), Inches(0.4))
set_text(tb.text_frame, "افزایش داده (Data Augmentation) — خطوط ۷ تا ۴۱", size=15, color=ACCENT_3, bold=True)

tb = add_text_box(sl, Inches(0.7), Inches(2.2), Inches(5.6), Inches(1.5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "تبدیلات آموزش:", size=14, color=TEXT_WHITE, bold=True)
add_paragraph(tf, "RandomCrop(32, padding=4) + RandomHorizontalFlip()", size=13, color=TEXT_WHITE, alignment=PP_ALIGN.LEFT, rtl=False)
add_paragraph(tf, "نرمال‌سازی با میانگین و انحراف معیار هر کانال CIFAR-10", size=13, color=TEXT_WHITE)
add_paragraph(tf, "تست: فقط نرمال‌سازی (بدون افزایش داده)", size=14, color=TEXT_MUTED, space_before=Pt(10))

add_code_block(sl, Inches(0.5), Inches(4.2), Inches(6), Inches(2.9),
    "# Data augmentation (partition.py)\ncifar10_mean = (0.4914, 0.4822, 0.4465)\ncifar10_std  = (0.2470, 0.2435, 0.2616)\n\ntrain_transform = Compose([\n    RandomCrop(32, padding=4),\n    RandomHorizontalFlip(),\n    ToTensor(),\n    Normalize(mean, std)\n])\n\n# Non-IID: 2 shards per client\nshards_per_client = 2", font_size=11)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۱۲ — حلقه اصلی آموزش
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "حلقه اصلی آموزش فدراتیو", "main.py — چرخه کامل آموزش")

add_shape(sl, Inches(0.5), Inches(1.6), Inches(12.3), Inches(5.3), BG_CARD, RGBColor(0x33, 0x44, 0x55))

tb = add_text_box(sl, Inches(6.5), Inches(1.8), Inches(6), Inches(5))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "برای هر راند (۱ تا ۲۰):", size=17, color=ACCENT_1, bold=True)

loop_steps = [
    ("مرحله ۱:", "سرور وزن‌های سراسری رو به همه کلاینت‌های انتخاب‌شده می‌فرسته"),
    ("مرحله ۲:", "هر کلاینت ۵ epoch روی داده محلی خودش آموزش می‌بینه"),
    ("مرحله ۳:", "کلاینت‌ها وزن‌های جدید + خطا + دقت رو برمی‌گردونند"),
    ("مرحله ۴:", "سرور با FedAvg میانگین وزنی می‌گیره"),
    ("مرحله ۵:", "ارزیابی هر کلاینت روی داده محلی خودش"),
    ("مرحله ۶:", "ارزیابی مدل سراسری روی داده تست (۱۰,۰۰۰ تصویر)"),
    ("مرحله ۷:", "ثبت دقت هر کلاس و توزیع خروجی‌ها"),
    ("مرحله ۸:", "کاهش نرخ یادگیری: lr *= 0.98"),
]
for label, desc in loop_steps:
    add_dual_run_paragraph(tf, label, desc, label_color=ACCENT_3, desc_color=TEXT_WHITE, label_size=14, desc_size=14)

# چپ: کد
add_code_block(sl, Inches(0.5), Inches(1.8), Inches(5.7), Inches(4.8),
    "# main.py — core loop (lines 104-205)\nfor round_idx in range(args.rounds):\n    global_weights = server.get_weights()\n\n    # Select clients\n    m = max(int(frac * num_users), 1)\n    idxs = np.random.choice(num_users, m)\n\n    for idx in idxs:\n        w, loss, acc = clients[idx].train(\n            global_weights,\n            epochs=5,\n            batch_size=128,\n            lr=current_lr\n        )\n        local_weights.append(w)\n        local_sizes.append(client.num_samples)\n\n    # Server aggregation\n    server.aggregate(local_weights, local_sizes)\n\n    # Global evaluation\n    loss, acc, per_class = server.evaluate(test)\n\n    # LR decay\n    current_lr *= 0.98", font_size=10)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۱۳ — نتایج
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "نتایج آموزش", "از فایل federated_learning_results.json")

results = [
    ("راند ۱", "۴۲.۰٪", "۴۱.۹٪", "۴۰.۶٪", "۱۱.۵٪"),
    ("راند ۲", "۴۹.۰٪", "۵۲.۱٪", "۴۹.۵٪", "۴۰.۸٪"),
    ("راند ۳", "۵۱.۵٪", "۵۵.۰٪", "۵۲.۰٪", "۴۸.۵٪"),
    ("راند ۲۳", "۶۷.۶٪", "۷۶.۹٪", "۶۹.۲٪", "۸۳.۰٪"),
    ("راند ۲۴", "۷۰.۰٪", "۸۰.۵٪", "۶۸.۲٪", "۸۴.۰٪"),
    ("راند ۲۵", "۶۹.۹٪", "۸۰.۱٪", "۶۷.۳٪", "۸۴.۸٪"),
    ("راند ۴۳", "۷۳.۵٪", "۷۸.۲٪", "۷۱.۹٪", "۸۶.۵٪"),
    ("راند ۵۰", "۷۳.۴٪", "۷۹.۶٪", "۷۳.۴٪", "۸۶.۰٪"),
]

headers = ["راند", "خروج ۲ (زودهنگام)", "خروج ۶ (نهایی)", "تطبیقی", "میانگین کلاینت"]
header_colors = [TEXT_WHITE, ACCENT_2, ACCENT_1, ACCENT_3, YELLOW]

y = Inches(1.6)
col_x = [Inches(9.4), Inches(7.1), Inches(4.8), Inches(2.5), Inches(0.5)]
col_w = [Inches(2.8), Inches(2.1), Inches(2.1), Inches(2.1), Inches(1.8)]

add_shape(sl, Inches(0.5), y, Inches(11.7), Inches(0.5), ACCENT_1)
for i, (hdr, hc) in enumerate(zip(headers, header_colors)):
    tb = add_text_box(sl, col_x[i], y + Pt(2), col_w[i], Inches(0.45))
    set_text(tb.text_frame, hdr, size=13, color=WHITE, bold=True, alignment=PP_ALIGN.CENTER)

y += Inches(0.55)
for row_idx, (rnd, e2, e6, adp, cli) in enumerate(results):
    bg = BG_CARD if row_idx % 2 == 0 else RGBColor(0x15, 0x1F, 0x30)
    add_shape(sl, Inches(0.5), y, Inches(11.7), Inches(0.5), bg, RGBColor(0x33, 0x44, 0x55))
    for i, val in enumerate([rnd, e2, e6, adp, cli]):
        tb = add_text_box(sl, col_x[i], y + Pt(2), col_w[i], Inches(0.45))
        c = header_colors[i] if i > 0 else TEXT_WHITE
        set_text(tb.text_frame, val, size=12, color=c, alignment=PP_ALIGN.CENTER)
    y += Inches(0.53)

add_shape(sl, Inches(0.5), y + Inches(0.2), Inches(11.7), Inches(1), BG_CARD, ACCENT_3)
tb = add_text_box(sl, Inches(0.7), y + Inches(0.3), Inches(11.3), Inches(0.8))
tf = tb.text_frame
tf.word_wrap = True
set_text(tf, "بیشترین دقت: ۸۰.۵٪ (خروج ۶، راند ۲۴)  |  نهایی: ۷۹.۶٪ در راند ۵۰", size=15, color=ACCENT_3, bold=True)
add_paragraph(tf, "مشاهده: خروج ۶ (مدل کامل) همیشه از خروجی‌های زودهنگام بهتر عمل می‌کنه. سقف دقت حدود ۸۰٪ مشاهده شد. دقت میانگین کلاینت‌ها ≈ ۸۶٪ (روی داده محلی).", size=13, color=TEXT_MUTED)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۱۴ — تغییرات و دلایل
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "تغییرات اعمال‌شده و دلایل آن‌ها", "تغییرات ۱ مارس ۲۰۲۶ و توضیح چرایی")

changes = [
    ("models/vit.py — تغییر از ResNet به ViT با خروج زودهنگام",
     [
         "چرا؟ ViT با خروج زودهنگام امکان استنتاج تطبیقی رو میده — نمونه‌های آسان زودتر خارج میشن و محاسبات کمتری مصرف می‌کنند.",
         "forward_adaptive() برای بهره‌وری زمان اجرا در استنتاج اضافه شد.",
         "EarlyExitLoss با وزن‌دهی خطی تضمین می‌کنه همه خروجی‌ها آموزش ببینند.",
         "Label Smoothing (0.1) از اطمینان بیش‌ازحد مدل جلوگیری می‌کنه.",
     ]),
    ("src/client.py — ارتقای بهینه‌ساز و افزودن ویژگی‌های پایداری",
     [
         "تغییر به AdamW: مدیریت بهتر تنظیم وزن + نرخ یادگیری تطبیقی.",
         "افزودن برش گرادیان (max_norm=10): جلوگیری از انفجار گرادیان در ترنسفورمرها.",
         "افزودن ذخیره تاریخچه آموزش برای نظارت بر پیشرفت بین راندها.",
         "افزودن ()evaluate و ()get_class_distribution برای تحلیل دقیق هر کلاینت.",
     ]),
    ("src/server.py — بهبود خط لوله ارزیابی",
     [
         "افزودن ردیابی دقت هر کلاس (هر ۱۰ کلاس CIFAR-10 به صورت جداگانه).",
         "افزودن ثبت توزیع خروجی برای مشاهده استفاده از هر لایه.",
         "افزودن ()evaluate_on_clients برای تحلیل عدالت فدراتیو.",
     ]),
    ("presentation_explained.html — ساخت ارائه پروژه",
     [
         "ارائه تعاملی HTML با ۶ اسلاید توضیح معماری. تم شیشه‌ای تیره.",
     ]),
]

y = Inches(1.6)
for title, items in changes:
    add_shape(sl, Inches(0.5), y, Inches(12.3), Inches(0.42), ACCENT_1)
    tb = add_text_box(sl, Inches(0.7), y + Pt(1), Inches(11.8), Inches(0.4))
    set_text(tb.text_frame, title, size=13, color=WHITE, bold=True)
    y += Inches(0.47)
    for item in items:
        tb = add_text_box(sl, Inches(0.7), y, Inches(11.8), Inches(0.35))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        make_rtl(p)
        r = p.add_run()
        r.text = "← " + item
        r.font.size = Pt(11)
        r.font.color.rgb = TEXT_WHITE
        r.font.name = FARSI_FONT
        y += Inches(0.32)
    y += Inches(0.1)


# ═══════════════════════════════════════════════════════════════
# اسلاید ۱۵ — خلاصه
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(sl, BG_DARK)
slide_title(sl, "خلاصه و نکات کلیدی")

add_shape(sl, Inches(0.5), Inches(1.6), Inches(12.3), Inches(5.3), BG_CARD, RGBColor(0x33, 0x44, 0x55))

tb = add_text_box(sl, Inches(0.7), Inches(1.8), Inches(11.8), Inches(5))
tf = tb.text_frame
tf.word_wrap = True

takeaways = [
    ("معماری:", "ویژن ترنسفورمر (ViT) با ۶ بلاک، امبدینگ ۱۹۲ بُعدی، ۳ سر اتنشن، ۶۴ پچ از هر تصویر."),
    ("نوآوری:", "۶ هد خروج زودهنگام امکان استنتاج تطبیقی رو میدن — پیش‌بینی‌های مطمئن لایه‌های باقی‌مانده رو رد می‌کنند و تا ۵/۶ محاسبات صرفه‌جویی میشه."),
    ("تابع خطا:", "EarlyExitLoss با وزن‌دهی خطی (خروجی‌های بعدی = وزن بیشتر) + Label Smoothing برای مقاومت."),
    ("یادگیری فدراتیو:", "۵ کلاینت به صورت محلی آموزش می‌بینند، سرور با FedAvg (وزنی بر اساس اندازه داده) تجمیع می‌کنه. پشتیبانی از IID و Non-IID."),
    ("بهینه‌ساز:", "AdamW با برش گرادیان (max_norm=10) برای آموزش پایدار ترنسفورمر."),
    ("نتایج:", "بیشترین دقت ≈ ۸۰.۵٪ روی تست CIFAR-10. خروجی‌های زودهنگام (خروج ۲) به ≈ ۷۳٪ رسیدند که نشون‌دهنده یادگیری مدل حتی در لایه‌های کم‌عمق است."),
    ("محل کانفیگ‌ها:", "تنظیمات مدل → vit.py خطوط ۵-۱۲  |  تنظیمات آموزش → main.py خطوط ۱۲-۲۷  |  آستانه خروج → vit.py خط ۱۲"),
]

for label, desc in takeaways:
    add_dual_run_paragraph(tf, label, desc, label_color=ACCENT_3, desc_color=TEXT_WHITE, label_size=15, desc_size=14)


# ═══════════════════════════════════════════════════════════════
# ذخیره
# ═══════════════════════════════════════════════════════════════
output_path = "/Users/sahar/almedia-project/Project_file/FL_ViT_EarlyExit_Presentation.pptx"
prs.save(output_path)
print(f"Presentation saved to: {output_path}")
print(f"Total slides: {len(prs.slides)}")
