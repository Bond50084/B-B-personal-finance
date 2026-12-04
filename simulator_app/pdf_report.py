"""PDF-Bericht des Vermögenssimulators im dunklen Behrens & Behrens Stil (A4, mehrseitig)."""
import io
import os
import textwrap
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

import plot_generator as pg
from plot_generator import BB_BG, BB_PANEL, BB_CREAM, BB_MUTED, BB_GOLD

A4 = (8.27, 11.69)
_HERE = os.path.dirname(os.path.abspath(__file__))
_BRAND = os.path.join(_HERE, '..', 'static', 'assets', 'brand')
REPORT_TITLE = 'Wealth Simulation Report'
DISCLAIMER = ('Model-based projection, not a forecast or investment advice. Results depend on the stated '
              'assumptions; past market behaviour does not guarantee future returns.')

CHARTS = [
    ('plot1', 'Wealth trajectories',
     'The gold line shows the median total wealth across all simulated market paths; the shaded band covers '
     'the range between the 5th and 80th percentile. Cash and portfolio medians are shown separately, the red '
     'dashed line marks the cash reserve that is kept on the account.'),
    ('plot2', 'Cumulative income and expenses',
     'Accumulated income per person, total income and total expenses since the start date. The cream line is '
     'the cumulative net cash flow before any investment returns.'),
    ('plot3', 'Monthly cash flow',
     'Monthly income and expenses, both growing with inflation. The net line shows the monthly surplus or gap '
     'that has to be covered from the cash reserve or the portfolio.'),
    ('plot4', 'Distribution of final wealth',
     'How often each final wealth level occurred across all simulations. The gold line marks the median, the '
     'red line the 5th percentile, i.e. the outcome of an unfavourable market environment.'),
    ('plot5', 'Liquidity risk over time',
     'Share of simulations in which the cash account falls below the reserve or reaches zero at a given month. '
     'This happens only once the portfolio is fully used up.'),
    ('plot6', 'Composition of median wealth',
     'Median wealth split into cash account and invested portfolio over time.'),
    ('plot7', 'Annual net cash flow',
     'Income minus expenses plus one-off payments per calendar year. Blue years add to wealth, red years '
     'are financed from the cash reserve or the portfolio.'),
    ('plot8', 'Probability of reaching a final wealth',
     'Cumulative distribution of final wealth: read the curve at a wealth level to see the probability of '
     'ending below it. The green line is the value reached with 90 % certainty.'),
]


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------
def _eur(v):
    return f"€ {v:,.0f}".replace('€ -', '− € ')


def _new_page():
    fig = plt.figure(figsize=A4)
    fig.patch.set_facecolor(BB_BG)
    return fig


def _logo(fig, name, rect):
    path = os.path.join(_BRAND, name)
    if not os.path.exists(path):
        return
    ax = fig.add_axes(rect)
    ax.imshow(mpimg.imread(path))
    ax.set_anchor('C')
    ax.axis('off')


def _rule(fig, y, x0=0.08, x1=0.92, color=BB_GOLD, lw=0.8):
    fig.add_artist(plt.Line2D([x0, x1], [y, y], color=color, linewidth=lw, transform=fig.transFigure))


def _chrome(fig, page_no, total_pages):
    """Kopf- und Fußzeile jeder Innenseite."""
    fig.text(0.08, 0.955, 'BEHRENS & BEHRENS  ·  CAPITAL MANAGEMENT', fontsize=7.5, color=BB_MUTED,
             ha='left', va='center')
    fig.text(0.92, 0.955, REPORT_TITLE, fontsize=7.5, color=BB_MUTED, ha='right', va='center', style='italic')
    _rule(fig, 0.942, lw=0.6)
    _rule(fig, 0.058, color='#3a3f45', lw=0.6)
    fig.text(0.08, 0.04, 'Confidential', fontsize=7, color=BB_MUTED, ha='left', va='center')
    fig.text(0.92, 0.04, f'{page_no} / {total_pages}', fontsize=7, color=BB_MUTED, ha='right', va='center')
    fig.text(0.5, 0.025, DISCLAIMER, fontsize=5.8, color='#7d7a72', ha='center', va='center', wrap=True)


def _section_title(fig, y, title, kicker=None):
    if kicker:
        fig.text(0.08, y + 0.028, kicker.upper(), fontsize=8, color=BB_GOLD, ha='left', va='bottom')
    fig.text(0.08, y, title, fontsize=21, color=BB_CREAM, ha='left', va='bottom')


def _tile(fig, x, y, w, h, label, value, note=None, accent=BB_CREAM):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.008',
                                  transform=fig.transFigure, facecolor=BB_PANEL, edgecolor='#33383e',
                                  linewidth=0.8))
    fig.add_artist(plt.Line2D([x, x], [y + 0.012, y + h - 0.012], color=BB_GOLD, linewidth=2,
                              transform=fig.transFigure))
    fig.text(x + 0.022, y + h - 0.022, label.upper(), fontsize=6.8, color=BB_MUTED, ha='left', va='top')
    fig.text(x + 0.022, y + h * 0.42, value, fontsize=17, color=accent, ha='left', va='center')
    if note:
        fig.text(x + 0.022, y + 0.016, note, fontsize=6.8, color=BB_MUTED, ha='left', va='bottom')


def _chart_png(fig_chart):
    """Diagramm ohne eigenen Titel als PNG rendern (der Titel steht in der Seitenüberschrift)."""
    for ax in fig_chart.axes:
        ax.set_title('')
    buf = io.BytesIO()
    fig_chart.savefig(buf, format='png', dpi=170, bbox_inches='tight', pad_inches=0.25,
                      facecolor=BB_PANEL)
    plt.close(fig_chart)
    buf.seek(0)
    # 8-Bit-RGB statt mpimg (float32-RGBA): ca. 1/5 des Speichers pro Diagramm
    from PIL import Image
    with Image.open(buf) as im:
        return np.asarray(im.convert('RGB'))


# ---------------------------------------------------------------------------
# Seiten
# ---------------------------------------------------------------------------
def _cover(pdf, r):
    fig = _new_page()
    start_year = r['start_date_str'][:4]
    end_year = r['end_date_str'][:4]
    _logo(fig, 'logo-1.png', [0.38, 0.70, 0.24, 0.15])
    _rule(fig, 0.655, x0=0.42, x1=0.58)
    fig.text(0.5, 0.60, REPORT_TITLE, fontsize=30, color=BB_CREAM, ha='center', va='center')
    fig.text(0.5, 0.555, f'Monte Carlo projection  ·  {start_year} – {end_year}', fontsize=12,
             color=BB_MUTED, ha='center', va='center', style='italic')
    client = r.get('client_name')
    if client:
        fig.text(0.5, 0.47, 'PREPARED FOR', fontsize=8, color=BB_GOLD, ha='center', va='center')
        fig.text(0.5, 0.44, client, fontsize=16, color=BB_CREAM, ha='center', va='center')
    fig.text(0.5, 0.38, datetime.now().strftime('%d %B %Y'), fontsize=10, color=BB_MUTED,
             ha='center', va='center')
    _logo(fig, 'logo-2.png', [0.36, 0.09, 0.28, 0.09])
    fig.text(0.5, 0.055, 'Confidential – prepared exclusively for the named recipient.', fontsize=7,
             color='#7d7a72', ha='center', va='center')
    pdf.savefig(fig, facecolor=BB_BG)
    plt.close(fig)


def _summary(pdf, r, page_no, total):
    fig = _new_page()
    _chrome(fig, page_no, total)
    _section_title(fig, 0.865, 'Key results', kicker='Summary')

    ruin = r.get('prob_ruin_any', r.get('prob_zero_cash_final', 0.0))
    tiles = [
        ('Median final wealth', _eur(r['median_final_wealth']), 'nominal, before tax'),
        ('Median after tax', _eur(r['median_final_wealth_after_taxes']), 'nominal, after capital gains tax'),
        ("In today's money", _eur(r['median_final_wealth_today_s_power']), 'after tax, adjusted for inflation'),
        ('With 90 % certainty', _eur(r['percentile_90_wealth']), 'at least this final wealth'),
        ('Adverse scenario', _eur(r['percentile_5']), '5th percentile of final wealth'),
        ('Risk of running out', ('< 1%' if 0 < ruin < 0.01 else f'{ruin:.0%}'), 'share of paths where cash hits zero',
         '#E07A6F' if ruin >= 0.10 else ('#E8C07D' if ruin > 0 else '#8FB996')),
    ]
    w, h, gap = 0.40, 0.095, 0.02
    for i, tile in enumerate(tiles):
        col, row = i % 2, i // 2
        x = 0.08 + col * (w + gap)
        y = 0.725 - row * (h + gap)
        _tile(fig, x, y, w, h, *tile)

    # Annahmen
    _section_title(fig, 0.405, 'Assumptions', kicker='Inputs')
    fmt_date = lambda s: datetime.strptime(s, '%Y-%m-%d').strftime('%b %Y')
    rows = [
        ('Simulation period', f"{fmt_date(r['start_date_str'])} – {fmt_date(r['end_date_str'])}"),
        ('Initial capital', _eur(r['initial_cash'])),
        ('Invested share', f"{r['invest_frac']:.0%}  ({_eur(r['initial_cash'] * r['invest_frac'])} in the portfolio)"),
        ('Cash reserve kept on account', _eur(r['threshold_cash'])),
        ('Monthly expenses (today)', _eur(r['initial_monthly_expenses'])),
        ('Inflation p.a.', f"{r['inflation_rate']:.1%}"),
        ('Market index', r['selected_market_index']),
        ('Capital gains tax', '25 % on realised gains'),
        ('Simulated market paths', f"{len(r['total_paths']):,}"),
    ]
    y = 0.375
    for label, value in rows:
        fig.text(0.08, y, label, fontsize=9.5, color=BB_MUTED, ha='left', va='center')
        fig.text(0.92, y, value, fontsize=9.5, color=BB_CREAM, ha='right', va='center')
        _rule(fig, y - 0.0125, color='#2f3439', lw=0.5)
        y -= 0.027

    note = ('Wealth is simulated month by month. Income and expenses grow with inflation; whenever the cash '
            'account falls below the reserve, portfolio units are sold (after tax) to top it up. A negative '
            'final wealth indicates expenses that could not be financed.')
    fig.text(0.08, 0.098, textwrap.fill(note, 140), fontsize=7.5, color=BB_MUTED, ha='left', va='bottom',
             linespacing=1.5)
    pdf.savefig(fig, facecolor=BB_BG)
    plt.close(fig)


def _chart_page(pdf, title, caption, image, index, page_no, total):
    fig = _new_page()
    _chrome(fig, page_no, total)
    _section_title(fig, 0.875, title, kicker=f'Chart {index}')
    fig.text(0.08, 0.862, textwrap.fill(caption, 125), fontsize=8.5, color=BB_MUTED, ha='left', va='top',
             linespacing=1.5)

    # Bild proportional in den freien Bereich einpassen
    img_h, img_w = image.shape[:2]
    box_x, box_y, box_w, box_h = 0.08, 0.09, 0.84, 0.68
    page_ratio = A4[1] / A4[0]
    w = box_w
    h = w * (img_h / img_w) / page_ratio
    if h > box_h:
        h = box_h
        w = h * (img_w / img_h) * page_ratio
    x = box_x + (box_w - w) / 2
    y = box_y + (box_h - h)
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.01',
                                  transform=fig.transFigure, facecolor=BB_PANEL, edgecolor='#33383e',
                                  linewidth=0.8, zorder=-1))
    ax = fig.add_axes([x, y, w, h])
    ax.imshow(image)
    ax.axis('off')
    pdf.savefig(fig, facecolor=BB_BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Einstieg
# ---------------------------------------------------------------------------
def build_pdf_report(output_buffer, r):
    """Schreibt den kompletten Bericht in `output_buffer`. `r` ist das gespeicherte Ergebnis-Dict aus /simulator/run."""
    arr = lambda k: np.array(r[k])
    df = pd.DataFrame(r['df_data'])
    df.index = pd.to_datetime(r['df_index_dates'])
    t = arr('t')
    total_paths = arr('total_paths')

    # Diagramme einzeln erzeugen und sofort als Bild ablegen (nie alle Figuren gleichzeitig im Speicher)
    chart_builders = {
        'plot1': lambda: pg.generate_plot1(t, arr('median_cash'), arr('median_port'), arr('p5_total'), arr('p80_total'),
                                           arr('median_total'), r['threshold_cash'], r['plot_params_text']),
        'plot2': lambda: pg.generate_plot2(t, arr('cum_first_person'), arr('cum_second_person'), arr('cum_expense'),
                                           arr('cum_income'), arr('cum_net'), r['threshold_cash'], r['text_plot_2_params']),
        'plot3': lambda: pg.generate_plot3(df),
        'plot4': lambda: pg.generate_plot4(total_paths, r['median_final_wealth'], r['percentile_5'], r['end_date_str']),
        'plot5': lambda: pg.generate_plot5(t, arr('prob_below_threshold'), arr('prob_zero_cash'), r['threshold_cash']),
        'plot6': lambda: pg.generate_plot6(t, arr('median_cash'), arr('median_port'), arr('median_total')),
        'plot7': lambda: pg.generate_plot7(df),
        'plot8': lambda: pg.generate_plot8(total_paths, r['median_final_wealth'], r['percentile_5'],
                                           r['percentile_90_wealth'], r['end_date_str']),
    }

    total = 2 + len(CHARTS)
    with plt.rc_context(pg._DARK_RC):
        with PdfPages(output_buffer) as pdf:
            info = pdf.infodict()
            info['Title'] = REPORT_TITLE
            info['Author'] = 'Behrens & Behrens Capital Management'
            _cover(pdf, r)
            _summary(pdf, r, 2, total)
            for i, (key, title, caption) in enumerate(CHARTS, start=1):
                with pg.theme('dark'):
                    image = _chart_png(chart_builders[key]())
                _chart_page(pdf, title, caption, image, i, 2 + i, total)
                del image
