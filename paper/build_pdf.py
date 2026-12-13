# -*- coding: utf-8 -*-
import re, sys, os, math, unicodedata
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table,
    TableStyle, PageBreak, NextPageTemplate, KeepTogether, CondPageBreak)
from reportlab.platypus.flowables import HRFlowable
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.graphics.shapes import Drawing, Line, Rect, String, Circle, PolyLine, Group, Polygon

MD, OUT = sys.argv[1], sys.argv[2]
BT = chr(96)

def clean(s):
    s = unicodedata.normalize('NFC', s)
    return s.replace('\u2011', '-').replace('\u2212', '-').replace('\u2013', '-')

raw = clean(open(MD, encoding='utf-8').read())

NAVY = colors.HexColor('#1F3A5F'); TEAL = colors.HexColor('#2A9D8F'); ORANGE = colors.HexColor('#E76F51')
AMBER = colors.HexColor('#E9A23B'); PURPLE = colors.HexColor('#7B5EA7'); SLATE = colors.HexColor('#5F6B7A')
LIGHT = colors.HexColor('#F3F6FA'); GRIDC = colors.HexColor('#D9DEE5'); TEXT = colors.HexColor('#222222')
GREEN = colors.HexColor('#2E7D4F'); RED = colors.HexColor('#B23A3A'); HILITE = colors.HexColor('#E2F2EE')

def alpha(c, a):
    return colors.Color(c.red, c.green, c.blue, alpha=a)

EXTRA = '\u00b7\u00d7\u2264\u2248\u2192\u2022\u00e9\u00e8\u0153'
needed = {ch for ch in raw + EXTRA if ord(ch) >= 32}
FAMILIES = [
 ('NotoSans', '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf', '/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf',
  '/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf', '/usr/share/fonts/truetype/noto/NotoSans-BoldItalic.ttf'),
 ('DejaVuSans', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  '/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf'),
]
FONT = None
for fam, r, b, i, bi in FAMILIES:
    if not all(os.path.exists(p) for p in (r, b, i, bi)):
        print('absent', fam); continue
    faces = [TTFont(fam + suf, p) for suf, p in (('', r), ('-B', b), ('-I', i), ('-BI', bi))]
    miss = set()
    for f in faces:
        miss |= {ch for ch in needed if ord(ch) not in f.face.charToGlyph}
    if miss:
        print('police', fam, 'caracteres manquants', sorted(hex(ord(c)) for c in miss)); continue
    for f in faces:
        pdfmetrics.registerFont(f)
    pdfmetrics.registerFontFamily(fam, normal=fam, bold=fam + '-B', italic=fam + '-I', boldItalic=fam + '-BI')
    FONT = fam; break
assert FONT, 'aucune police ne couvre le texte'
print('police', FONT)
pdfmetrics.registerFont(TTFont('Mono', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'))
F, FB, FI = FONT, FONT + '-B', FONT + '-I'

body = ParagraphStyle('Body', fontName=F, fontSize=9.6, leading=13.8, alignment=TA_JUSTIFY, textColor=TEXT, spaceAfter=5)
h2 = ParagraphStyle('H2', fontName=FB, fontSize=15, leading=19, textColor=NAVY, spaceBefore=12, spaceAfter=3, keepWithNext=1)
h3 = ParagraphStyle('H3', fontName=FB, fontSize=11.2, leading=15, textColor=NAVY, spaceBefore=10, spaceAfter=4, keepWithNext=1)
bullet = ParagraphStyle('Bullet', parent=body, leftIndent=15, bulletIndent=4, spaceAfter=2.5, bulletFontName=F)
cell = ParagraphStyle('Cell', fontName=F, fontSize=8.1, leading=10.3, textColor=TEXT)
cellR = ParagraphStyle('CellR', parent=cell, alignment=TA_RIGHT)
headc = ParagraphStyle('Head', parent=cell, fontName=FB, textColor=colors.white)
headcR = ParagraphStyle('HeadR', parent=headc, alignment=TA_RIGHT)
caption = ParagraphStyle('Cap', fontName=FI, fontSize=8.4, leading=11, textColor=SLATE, alignment=TA_CENTER, spaceBefore=4, spaceAfter=12)
mono = ParagraphStyle('Mono', fontName='Mono', fontSize=8.4, leading=12, textColor=NAVY)

def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def inline(s):
    s = esc(s)
    s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)
    s = re.sub(r'(?<![\*\w])\*(?!\s)(.+?)(?<!\s)\*(?!\w)', r'<i>\1</i>', s)
    s = re.sub(BT + r'(.+?)' + BT, r'<font name="Mono">\1</font>', s)
    return s

def plain(s):
    return s.replace('**', '').replace(BT, '').replace('*', '')

def fmt(v, nd):
    return ('%.*f' % (nd, v)).replace('.', ',')

# ---------------------------------------------------------------- graphiques
class Plot:
    def __init__(self, w, h, l, r, b, t):
        self.d = Drawing(w, h); self.w, self.h = w, h
        self.x0, self.x1, self.y0, self.y1 = l, w - r, b, h - t
    def setY(self, lo, hi):
        self.lo, self.hi = lo, hi
    def Y(self, v):
        return self.y0 + (v - self.lo) / (self.hi - self.lo) * (self.y1 - self.y0)
    def text(self, x, y, s, size=7, color=SLATE, anchor='start', font=None, angle=0, bg=False):
        if bg:
            tw = pdfmetrics.stringWidth(s, font or F, size)
            bx = x - (tw if anchor == 'end' else tw / 2 if anchor == 'middle' else 0)
            self.d.add(Rect(bx - 1.2, y - 1.6, tw + 2.4, size + 1.4, fillColor=colors.white, strokeColor=None))
        st = String(0, 0, s, fontName=font or F, fontSize=size, fillColor=color, textAnchor=anchor)
        if angle:
            a = math.radians(angle)
            g = Group(st); g.transform = (math.cos(a), math.sin(a), -math.sin(a), math.cos(a), x, y); self.d.add(g)
        else:
            st.x, st.y = x, y; self.d.add(st)
    def yaxis(self, ticks, nd, suffix='', label=None):
        for v in ticks:
            y = self.Y(v)
            self.d.add(Line(self.x0, y, self.x1, y, strokeColor=GRIDC, strokeWidth=0.5))
            self.text(self.x0 - 4, y - 2.5, fmt(v, nd) + suffix, anchor='end')
        self.d.add(Line(self.x0, self.y0, self.x1, self.y0, strokeColor=SLATE, strokeWidth=0.8))
        if label:
            self.text(11, (self.y0 + self.y1) / 2, label, size=7.4, anchor='middle', angle=90)
    def legend(self, items, y=None, x=None):
        x = self.x0 if x is None else x; y = self.h - 12 if y is None else y
        xstart = x
        for lab, col, kind in items:
            need = (16 if kind in ('line', 'dash', 'box') else 11) + pdfmetrics.stringWidth(lab, F, 7.2)
            if x > xstart and x + need > self.w - 4:
                x = xstart; y -= 10
            if kind == 'dot':
                self.d.add(Circle(x + 4, y + 2.5, 3.2, fillColor=col, strokeColor=colors.white, strokeWidth=0.6))
            elif kind == 'line':
                self.d.add(Line(x, y + 2.5, x + 12, y + 2.5, strokeColor=col, strokeWidth=1.8))
            elif kind == 'dash':
                self.d.add(Line(x, y + 2.5, x + 12, y + 2.5, strokeColor=col, strokeWidth=1.2, strokeDashArray=[3, 2]))
            elif kind == 'x':
                self.d.add(Line(x + 1, y - 0.5, x + 7, y + 5.5, strokeColor=col, strokeWidth=1.6))
                self.d.add(Line(x + 1, y + 5.5, x + 7, y - 0.5, strokeColor=col, strokeWidth=1.6))
            elif kind == 'box':
                self.d.add(Rect(x, y - 1, 12, 7, fillColor=col, strokeColor=None))
            off = 16 if kind in ('line', 'dash', 'box') else 11
            self.text(x + off, y, lab, size=7.2, color=TEXT)
            x += off + pdfmetrics.stringWidth(lab, F, 7.2) + 14

W = 470

def fig_scores():
    subs = [('b1u_lm', 0.093456, 0), ('b1u_full', 0.093135, 0), ('combo_full', 0.086110, 0), ('w2v_full', 0.079954, 1),
            ('w2v_kdsel', 0.078688, 1), ('avg70_kdsel', 0.076999, 1), ('avg70_xsel', 0.076267, 1), ('jml_xsel', 0.073894, 2),
            ('jml_pl_xsel', 0.073765, 2), ('jml_avg30_xsel', 0.073352, 2), ('jml_sc_xsel', 0.072931, 3), ('jml_sc2_xsel', 0.071009, 3),
            ('jml_avg3h_xsel', 0.069647, 3), ('w2vclean_xsel', 0.069236, 3), ('union_fw4', 0.068860, 4), ('union_wcl_fw4', 0.068408, 4)]
    phases = [('OmniASR 300M + KenLM', SLATE), ('w2v-BERT 2.0 + vérification', TEAL), ('Données JML', AMBER),
              ('InterCTC + SC-CTC', PURPLE), ('Union avec FonW2V', ORANGE)]
    p = Plot(W, 268, 48, 8, 74, 30); p.setY(0.065, 0.096)
    n = len(subs); step = (p.x1 - p.x0) / n
    xs = [p.x0 + (k + 0.5) * step for k in range(n)]
    for ph in range(len(phases)):
        idx = [k for k, s in enumerate(subs) if s[2] == ph]
        p.d.add(Rect(xs[idx[0]] - step / 2, p.y0, step * len(idx), p.y1 - p.y0, fillColor=alpha(phases[ph][1], 0.08), strokeColor=None))
    p.yaxis([0.065 + 0.005 * k for k in range(7)], 3, label='Score public Zindi (plus bas = meilleur)')
    pts = []
    for k, s in enumerate(subs):
        pts += [xs[k], p.Y(s[1])]
    p.d.add(PolyLine(pts, strokeColor=NAVY, strokeWidth=1.4))
    for k, s in enumerate(subs):
        x, y = xs[k], p.Y(s[1])
        p.d.add(Circle(x, y, 3.4, fillColor=phases[s[2]][1], strokeColor=colors.white, strokeWidth=0.8))
        p.text(x, y + 6.5, fmt(s[1], 4), size=6.2, color=NAVY, anchor='middle')
        p.text(x + 2, p.y0 - 6, s[0], size=6.6, color=TEXT, anchor='end', angle=40)
    p.text(xs[-1] - 4, p.Y(0.0684) - 16, '-27 % depuis b1u_lm', size=7.4, color=ORANGE, anchor='end', font=FB)
    p.legend([(lab, col, 'dot') for lab, col in phases])
    return p.d

def fig_frugal():
    p = Plot(W, 262, 46, 12, 36, 30)
    xlo, xhi = 200, 1250
    def X(v):
        return p.x0 + (v - xlo) / (xhi - xlo) * (p.x1 - p.x0)
    p.setY(0, 1.3)
    p.d.add(Rect(p.x0, p.Y(0), X(1000) - p.x0, p.Y(1) - p.Y(0), fillColor=alpha(GREEN, 0.09), strokeColor=None))
    p.yaxis([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], 1, label='RTF sur un cœur CPU')
    for v in range(200, 1300, 100):
        p.text(X(v), p.y0 - 11, str(v), size=7, anchor='middle')
    p.text((p.x0 + p.x1) / 2, p.y0 - 24, 'Taille totale des poids (Mo, modèle de langue compris)', size=7.4, anchor='middle')
    p.d.add(Line(X(1000), p.y0, X(1000), p.y1, strokeColor=RED, strokeWidth=1, strokeDashArray=[4, 2]))
    p.d.add(Line(p.x0, p.Y(1), p.x1, p.Y(1), strokeColor=RED, strokeWidth=1, strokeDashArray=[4, 2]))
    p.text(X(1000) + 3, p.Y(0.06), 'limite 1 000 Mo', size=6.8, color=RED)
    p.text(p.x0 + 4, p.Y(1) + 3, 'limite RTF = 1', size=6.8, color=RED)
    sub = [(366, 0.45), (732, 0.90), (606, 0.74), (961, 0.82), (961, 0.80), (961, 0.84), (964, 0.81), (964, 0.79), (964, 0.81),
           (964, 0.83), (964, 0.82), (964, 0.86), (964, 0.87), (965, 0.899), (965, 0.903)]
    for x, y in sub:
        p.d.add(Circle(X(x), p.Y(y), 3, fillColor=NAVY, strokeColor=colors.white, strokeWidth=0.6))
    p.text(X(366) + 6, p.Y(0.45) - 2.5, 'b1u_lm', size=6.8, color=TEXT)
    p.text(X(606) + 6, p.Y(0.74) - 2.5, 'w2v_full', size=6.8, color=TEXT)
    p.text(X(732) - 6, p.Y(0.90) - 2.5, 'combo_full', size=6.8, color=TEXT, anchor='end')
    p.d.add(Line(X(955), p.Y(0.80), X(890), p.Y(0.66), strokeColor=SLATE, strokeWidth=0.5))
    p.text(X(888), p.Y(0.66) - 9, '10 soumissions w2v-BERT', size=6.8, color=TEXT, anchor='end')
    p.text(X(888), p.Y(0.66) - 17, '961 à 964 Mo, RTF 0,79 à 0,87', size=6.6, color=SLATE, anchor='end')
    p.text(X(958), p.Y(0.93) + 2, 'unions FonW2V (RTF 0,90)', size=6.8, color=NAVY, anchor='end', font=FB)
    rej = [(534, 0.51, 'LLM factorisé : frugal, mais erreur \u00d73', 'start'), (224, 0.085, 'SenseVoice seul : erreur \u00d717', 'start'),
           (1188, 1.006, 'a3h + XLS-R|+ SenseVoice', 'end')]
    for x, y, lab, anc in rej:
        cx, cy = X(x), p.Y(y)
        p.d.add(Line(cx - 3.2, cy - 3.2, cx + 3.2, cy + 3.2, strokeColor=ORANGE, strokeWidth=1.6))
        p.d.add(Line(cx - 3.2, cy + 3.2, cx + 3.2, cy - 3.2, strokeColor=ORANGE, strokeWidth=1.6))
        if anc == 'start':
            p.text(cx + 6, cy - 2.5, lab, size=6.8, color=ORANGE, anchor=anc)
        else:
            for j, part in enumerate(lab.split('|')):
                p.text(cx - 2, cy - 12 - 8.5 * j, part, size=6.8, color=ORANGE, anchor=anc)
    cx, cy = X(919), p.Y(1.27)
    p.d.add(Polygon([cx - 4, cy - 3, cx + 4, cy - 3, cx, cy + 4], fillColor=ORANGE, strokeColor=None))
    p.text(cx - 7, cy - 3, 'distil-whisper : RTF 2,47 (hors échelle)', size=6.8, color=ORANGE, anchor='end')
    p.legend([('Soumission conforme', NAVY, 'dot'), ('Essai rejeté', ORANGE, 'x'), ('Zone conforme', alpha(GREEN, 0.25), 'box')])
    return p.d

def fig_oracle():
    ks = ['1', '2', '4', '8', '16']
    ser = [('a3h (w2v-BERT SC-CTC)', [0.1229, 0.1075, 0.0966, 0.0897, 0.0848], NAVY),
           ('FonW2V', [0.1299, 0.1152, 0.1036, 0.0956, 0.0902], TEAL),
           ('Union des deux listes', [0.1060, None, 0.0828, None, 0.0715], ORANGE)]
    p = Plot(W, 236, 46, 12, 40, 28); p.setY(0.06, 0.14)
    p.yaxis([0.06 + 0.01 * k for k in range(9)], 2, label='Score composite (test interne)')
    step = (p.x1 - p.x0) / len(ks); xs = [p.x0 + (k + 0.5) * step for k in range(len(ks))]
    for k, lab in enumerate(ks):
        p.text(xs[k], p.y0 - 11, 'oracle@' + lab, size=7.2, color=TEXT, anchor='middle')
    p.text((p.x0 + p.x1) / 2, p.y0 - 25, 'Nombre d\'hypothèses parmi lesquelles un oracle choisit la meilleure', size=7.2, anchor='middle')
    y = p.Y(0.1187)
    p.d.add(Line(p.x0, y, p.x1, y, strokeColor=RED, strokeWidth=1, strokeDashArray=[4, 2]))
    p.text(p.x1 - 2, y + 3, 'choix réel du système union : 0,1187', size=6.8, color=RED, anchor='end')
    for name, vals, col in ser:
        pts = []
        for k, v in enumerate(vals):
            if v is not None:
                pts += [xs[k], p.Y(v)]
        p.d.add(PolyLine(pts, strokeColor=col, strokeWidth=1.8))
        for k, v in enumerate(vals):
            if v is not None:
                p.d.add(Circle(xs[k], p.Y(v), 2.8, fillColor=col, strokeColor=colors.white, strokeWidth=0.6))
                dy = 5 if name == 'FonW2V' else -11
                p.text(xs[k] + 7, p.Y(v) + dy, fmt(v, 4), size=6.2, color=col, bg=True)
    p.legend([(n, c, 'line') for n, _, c in ser])
    return p.d

def fig_gains():
    items = [('KenLM, tête syllabique,|passage à w2v-BERT 2.0', 0.0135, 54, TEAL), ('InterCTC + Self-Conditioned|CTC, syllabes', 0.0037, 15, PURPLE),
             ('Données JML et|pseudo-étiquettes', 0.0029, 12, AMBER), ('Vérification par un|second modèle (KD, XLS-R)', 0.0020, 8, NAVY),
             ('Moyenne de poids avg70', 0.0017, 7, TEAL), ('Union avec FonW2V', 0.0008, 3, ORANGE), ('Finition sur données|vérifiées', 0.0004, 2, PURPLE)]
    p = Plot(W, 230, 128, 60, 26, 8)
    def X(v):
        return p.x0 + v / 0.015 * (p.x1 - p.x0)
    for v in [0, 0.005, 0.010, 0.015]:
        p.d.add(Line(X(v), p.y0, X(v), p.y1, strokeColor=GRIDC, strokeWidth=0.5))
        p.text(X(v), p.y0 - 11, ('-' if v else '') + fmt(v, 3), size=7, anchor='middle')
    rowh = (p.y1 - p.y0) / len(items)
    for k, (lab, v, pct, col) in enumerate(items):
        yc = p.y1 - (k + 0.5) * rowh; bh = rowh * 0.58
        p.d.add(Rect(p.x0, yc - bh / 2, X(v) - p.x0, bh, fillColor=col, strokeColor=None))
        p.text(X(v) + 5, yc - 2.8, '-' + fmt(v, 4) + '  (' + str(pct) + ' %)', size=7.6, color=NAVY, font=FB)
        parts = lab.split('|')
        for j, part in enumerate(parts):
            p.text(p.x0 - 6, yc - 2.8 + (len(parts) - 1) * 4.4 - j * 8.8, part, size=7.2, color=TEXT, anchor='end')
    p.d.add(Line(p.x0, p.y0, p.x0, p.y1, strokeColor=SLATE, strokeWidth=0.8))
    return p.d

FIGS = {
 'Résumé': (fig_scores, 'Progression du score public Zindi au fil des 16 soumissions principales (plus bas est meilleur). Les couleurs regroupent les familles de systèmes.'),
 '4.9': (fig_frugal, 'Taille et vitesse des soumissions et des essais rejetés, mesurées par le script officiel de frugalité.'),
 '4.11': (fig_oracle, "Meilleure hypothèse possible (oracle) selon le nombre d'hypothèses examinées. L'union des deux listes réduit nettement le plafond atteignable."),
 '5.1': (fig_gains, 'Attribution de la baisse du score public, de 0,0935 à 0,0684, aux principales familles de changements.'),
}
fig_no = [0]
def figure(key):
    fn, cap = FIGS[key]
    fig_no[0] += 1
    d = fn(); d.hAlign = 'CENTER'
    return [Spacer(1, 4), KeepTogether([d, Paragraph('<b>Figure %d.</b> %s' % (fig_no[0], esc(cap)), caption)])]

# ---------------------------------------------------------------- tableaux
def make_table(lines, avail):
    rows = [[c.strip() for c in l.strip().strip('|').split('|')] for l in lines]
    spec = rows[1]; rows = [rows[0]] + rows[2:]
    ncol = len(rows[0])
    right = [s.strip().endswith(':') for s in spec]
    lens = [max(len(plain(r[j])) for r in rows if j < len(r)) for j in range(ncol)]
    def wordw(r, j, font):
        words = plain(r[j]).split() if j < len(r) else []
        return max([pdfmetrics.stringWidth(x, font, 8.1) for x in words] + [0])
    minw = []
    for j in range(ncol):
        m = max([wordw(rows[0], j, FB)] + [wordw(r, j, FB) for r in rows[1:]])
        short = max(pdfmetrics.stringWidth(plain(r[j]), FB, 8.1) for r in rows[1:] if j < len(r))
        if short <= 62:
            m = max(m, short)
        minw.append(max(m + 10, 28))
    weights = [min(max(l, 4), 46) for l in lens]
    widths = [max(minw[k], avail * weights[k] / sum(weights)) for k in range(ncol)]
    for _ in range(6):
        excess = sum(widths) - avail
        if excess <= 0.01: break
        slack = [widths[k] - minw[k] for k in range(ncol)]
        tot = sum(slack)
        if tot <= 0: break
        for k in range(ncol):
            widths[k] -= excess * slack[k] / tot
    if sum(widths) < avail:
        big = max(range(ncol), key=lambda k: widths[k])
        widths[big] += avail - sum(widths)
    if sum(widths) > avail + 0.5:
        f = avail / sum(widths); widths = [w * f for w in widths]
    vcol = [k for k, h in enumerate(rows[0]) if plain(h).lower().startswith('verdict')]
    data, style = [], [('BACKGROUND', (0, 0), (-1, 0), NAVY), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3.4),
        ('LEFTPADDING', (0, 0), (-1, -1), 4.5), ('RIGHTPADDING', (0, 0), (-1, -1), 4.5),
        ('LINEBELOW', (0, 1), (-1, -1), 0.4, GRIDC), ('LINEBELOW', (0, -1), (-1, -1), 0.9, NAVY)]
    for ri, r in enumerate(rows):
        r = (r + [''] * ncol)[:ncol]
        out = []
        for j, c in enumerate(r):
            if ri == 0:
                out.append(Paragraph(inline(c), headcR if right[j] else headc)); continue
            st = cellR if right[j] else cell
            txt = inline(c)
            if j in vcol:
                low = plain(c).lower()
                col = RED if (low.startswith('échec') or 'hors limites' in low) else GREEN if 'réussi' in low else None
                if col is not None:
                    txt = '<font color="%s">%s</font>' % (col.hexval().replace('0x', '#'), txt)
            out.append(Paragraph(txt, st))
        data.append(out)
        if ri > 0:
            filled = [c for c in r if c.strip() and c.strip() != '-']
            if filled and all(c.strip().startswith('**') and c.strip().endswith('**') for c in filled):
                style.append(('BACKGROUND', (0, ri), (-1, ri), HILITE))
            elif ri % 2 == 0:
                style.append(('BACKGROUND', (0, ri), (-1, ri), LIGHT))
    t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle(style))
    return [Spacer(1, 3), t, Spacer(1, 9)]

# ---------------------------------------------------------------- pages
def draw_page(c, doc):
    w, h = A4
    c.saveState()
    c.setStrokeColor(GRIDC); c.setLineWidth(0.6)
    c.line(doc.leftMargin, h - 13 * mm, w - doc.rightMargin, h - 13 * mm)
    c.line(doc.leftMargin, 13 * mm, w - doc.rightMargin, 13 * mm)
    c.setFont(F, 7.6); c.setFillColor(SLATE)
    c.drawString(doc.leftMargin, h - 11 * mm, 'Reconnaissance de la parole tonale pour le fongbe')
    c.drawRightString(w - doc.rightMargin, h - 11 * mm, 'Rapport scientifique \u00b7 décembre 2026')
    c.drawString(doc.leftMargin, 9 * mm, 'VynoDePal \u00b7 Projet Fongbe ASR')
    c.setFont(FB, 7.8); c.setFillColor(NAVY)
    c.drawRightString(w - doc.rightMargin, 9 * mm, 'Page %d' % doc.page)
    c.restoreState()

def draw_cover(c, doc):
    w, h = A4
    c.saveState()
    c.setFillColor(NAVY); c.rect(0, h - 140 * mm, w, 140 * mm, stroke=0, fill=1)
    c.setFillColor(TEAL); c.rect(0, h - 142 * mm, w, 2 * mm, stroke=0, fill=1)
    c.setFont(FB, 9.5); c.drawString(22 * mm, h - 32 * mm, 'RAPPORT SCIENTIFIQUE  \u00b7  PROJET FONGBE ASR')
    p = Paragraph('Reconnaissance automatique de la parole tonale pour le fongbe',
                  ParagraphStyle('CT', fontName=FB, fontSize=28, leading=34, textColor=colors.white))
    pw, ph = p.wrap(w - 44 * mm, 120 * mm); y = h - 40 * mm - ph; p.drawOn(c, 22 * mm, y)
    s = Paragraph('Réussites et échecs des expériences menées pour le Frugal Tonal ASR Challenge for Fongbe (Zindi)',
                  ParagraphStyle('CS', fontName=F, fontSize=13, leading=18, textColor=colors.HexColor('#D6E2EE')))
    sw, sh = s.wrap(w - 64 * mm, 60 * mm); s.drawOn(c, 22 * mm, y - 9 * mm - sh)
    c.setFillColor(colors.HexColor('#AFC3D6')); c.setFont(F, 9)
    c.drawString(22 * mm, h - 128 * mm, 'VynoDePal   \u00b7   Période couverte : 24 novembre au 11 décembre 2026   ·   Version du 13 décembre 2026')
    tiles = [('0,068408', 'meilleur score public Zindi (union w2v-BERT + FonW2V)'),
             ('-27 %', 'd\'erreur par rapport à la première soumission avec KenLM (0,093456)'),
             ('965 Mo', 'RTF 0,90 sur un cœur CPU et 1,55 Go : limites de frugalité respectées'),
             ('56', 'expériences de la compétition documentées, réussites et échecs')]
    tw = (w - 44 * mm - 3 * 5 * mm) / 4; th = 33 * mm; ty = h - 184 * mm
    ls = ParagraphStyle('TL', fontName=F, fontSize=7.8, leading=10, textColor=SLATE)
    for k, (val, lab) in enumerate(tiles):
        x = 22 * mm + k * (tw + 5 * mm)
        c.setFillColor(LIGHT); c.rect(x, ty, tw, th, stroke=0, fill=1)
        c.setFillColor(TEAL); c.rect(x, ty + th - 1.6 * mm, tw, 1.6 * mm, stroke=0, fill=1)
        c.setFillColor(NAVY); c.setFont(FB, 17); c.drawString(x + 4 * mm, ty + th - 11.5 * mm, val)
        lp = Paragraph(lab, ls); lw, lh = lp.wrap(tw - 8 * mm, 20 * mm); lp.drawOn(c, x + 4 * mm, ty + th - 15 * mm - lh)
    c.setFillColor(NAVY); c.setFont(FB, 11.5); c.drawString(22 * mm, h - 200 * mm, 'Contenu du rapport')
    phases = [('Partie 1', 'Données, métrique officielle et protocole', ''), ('Partie 2', 'Chronologie des 18 soumissions et frugalité', ''), ('Partie 3', 'Encodeurs, données incertaines et données JML', ''), ('Partie 4', 'Choix dans le N-best, compression et FonW2V', ''), ('Partie 5', 'Union des N-best : le système final à 0,068408', ''), ('Annexe', 'Table des 56 expériences de la compétition', '')]
    yy = h - 211 * mm
    for tag, title, date in phases:
        c.setFillColor(TEAL if tag != 'Annexe' else SLATE); c.roundRect(22 * mm, yy - 1.6 * mm, 19 * mm, 6 * mm, 1.5 * mm, stroke=0, fill=1)
        c.setFillColor(colors.white); c.setFont(FB, 8); c.drawCentredString(31.5 * mm, yy, tag)
        c.setFillColor(TEXT); c.setFont(F, 9.6); c.drawString(45 * mm, yy, title)
        c.setFillColor(SLATE); c.setFont(F, 8.6); c.drawRightString(w - 22 * mm, yy, date)
        c.setStrokeColor(GRIDC); c.setLineWidth(0.5); c.line(45 * mm, yy - 3.4 * mm, w - 22 * mm, yy - 3.4 * mm)
        yy -= 10 * mm
    note = Paragraph('Les scores de la compétition sont ceux du classement public Zindi au 11 décembre 2026. Les modèles et les données '
                     'restent soumis aux conditions de la compétition et du corpus J\'aime Ma Langue.',
                     ParagraphStyle('CN', fontName=FI, fontSize=7.8, leading=10.5, textColor=SLATE))
    nw, nh = note.wrap(w - 44 * mm, 20 * mm); note.drawOn(c, 22 * mm, 16 * mm)
    c.restoreState()

class Doc(BaseDocTemplate):
    def __init__(self, fn, **kw):
        super().__init__(fn, **kw)
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id='f', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate('cover', [Frame(0, 0, A4[0], A4[1], id='c')], onPage=draw_cover),
                               PageTemplate('normal', [fr], onPage=draw_page)])
        self.bm = 0
    def beforeDocument(self):
        self.bm = 0
    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name in ('H2', 'H3'):
            lvl = 0 if fl.style.name == 'H2' else 1
            txt = fl.getPlainText(); key = 'bm%d' % self.bm; self.bm += 1
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(txt, key, level=lvl, closed=True)
            self.notify('TOCEntry', (lvl, txt, self.page, key))

doc = Doc(OUT, pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm, topMargin=20 * mm, bottomMargin=19 * mm,
          title='Reconnaissance automatique de la parole tonale pour le fongbe', author='VynoDePal',
          subject='Rapport scientifique : expériences du Frugal Tonal ASR Challenge for Fongbe (Zindi)')
AV = doc.width

story = [Spacer(1, 1), NextPageTemplate('normal'), PageBreak()]
story.append(Paragraph('Table des matières', ParagraphStyle('TT', fontName=FB, fontSize=17, leading=22, textColor=NAVY, spaceAfter=10)))
toc = TableOfContents(); toc.dotsMinLevel = 0
toc.levelStyles = [ParagraphStyle('T0', fontName=FB, fontSize=9.8, leading=14, textColor=NAVY, spaceBefore=4),
                   ParagraphStyle('T1', fontName=F, fontSize=8.6, leading=11.6, leftIndent=14, textColor=TEXT)]
story += [toc, PageBreak()]

lines = raw.split('\n')
start = next(k for k, l in enumerate(lines) if l.strip() == '## Résumé')
lines = lines[start:]
cur_key = [None]

def flush_fig():
    if cur_key[0] in FIGS:
        story.extend(figure(cur_key[0]))
    cur_key[0] = None

def fig_key(t):
    if t == 'Résumé':
        return t
    m = re.match(r'^(\d+\.\d+)\b', t)
    return m.group(1) if m else None

def body_text(s):
    return s.replace(' \u2014 ', ' - ').replace('\u2014', '-')

i = 0
while i < len(lines):
    l = lines[i]; s = l.strip()
    if not s or s == '---':
        i += 1; continue
    if s.startswith('## ') or s.startswith('### '):
        flush_fig()
        lvl = 2 if s.startswith('## ') else 3
        t = s[lvl + 1:].strip().replace(' \u2014 ', ' : ').replace('\u2014', '-')
        if lvl == 2:
            if t.startswith('1. ') or t.startswith('Annexe'):
                story.append(PageBreak())
            elif t != 'Résumé':
                story.append(CondPageBreak(80 * mm))
            story.append(Paragraph(inline(t), h2))
            hr = HRFlowable(width='100%', thickness=1.3, color=TEAL, spaceBefore=1, spaceAfter=8); hr.keepWithNext = 1
            story.append(hr)
        else:
            story.append(Paragraph(inline(t), h3))
        cur_key[0] = fig_key(t)
        i += 1; continue
    if s.startswith('|'):
        tl = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            tl.append(body_text(lines[i])); i += 1
        story.extend(make_table(tl, AV)); continue
    if l.startswith('    '):
        cl = []
        while i < len(lines) and lines[i].startswith('    '):
            cl.append(lines[i].strip()); i += 1
        t = Table([[Paragraph(esc(body_text(x)), mono)] for x in cl], colWidths=[AV])
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), LIGHT), ('LINEBEFORE', (0, 0), (0, -1), 2.4, TEAL),
                               ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
        story += [Spacer(1, 3), t, Spacer(1, 8)]; continue
    if s.startswith('- '):
        while i < len(lines) and lines[i].strip().startswith('- '):
            story.append(Paragraph(inline(body_text(lines[i].strip()[2:])), bullet, bulletText='\u2022')); i += 1
        story.append(Spacer(1, 3)); continue
    m = re.match(r'^(\d+)\. (.*)$', s)
    if m:
        while i < len(lines):
            m = re.match(r'^(\d+)\. (.*)$', lines[i].strip())
            if not m: break
            story.append(Paragraph(inline(body_text(m.group(2))), bullet, bulletText=m.group(1) + '.')); i += 1
        story.append(Spacer(1, 3)); continue
    story.append(Paragraph(inline(body_text(s.rstrip())), body)); i += 1
flush_fig()

doc.multiBuild(story)
from pypdf import PdfReader
r = PdfReader(OUT)
print('pages', len(r.pages), 'taille', os.path.getsize(OUT), 'figures', fig_no[0])

