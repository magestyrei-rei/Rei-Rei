"""
app.py  ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ  Football Stats Live Web App
Avvio locale : python app.py
Cloud        : vedi README_DEPLOY.md
"""

import os, re, json, time, sqlite3, threading
from datetime import datetime
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory, Response
import ml
import hmac

try:
    import requests as req_lib
    HAS_REQUESTS = True
except ImportError:
    import urllib.request, urllib.parse
    HAS_REQUESTS = False

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ Config ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
API_KEY      = os.environ.get('API_KEY', '')
API_BASE     = 'https://v3.football.api-sports.io'
DB_PATH      = Path(__file__).parent / 'football.db'
POLL_SECONDS = int(os.environ.get('POLL_SECONDS', '900'))   # default 15 min
PORT         = int(os.environ.get('PORT', '5000'))

app = Flask(__name__, template_folder='templates', static_folder='static')

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ DB helper ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=15000")
    except Exception:
        pass
    return conn

def query(sql, params=()):
    conn = get_db()
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def execute(sql, params=()):
    conn = get_db()
    conn.execute(sql, params)
    conn.commit()
    conn.close()

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ Stats engine ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
def mkt_stats(values):
    """
    values: list of True/False/None (ordered date ASC)
    Returns {pct, count, total, max_pos, max_neg, delay}
    """
    valid = [v for v in values if v is not None]
    n = len(valid)
    if n == 0:
        return {'pct': 0.0, 'count': 0, 'total': 0,
                'max_pos': 0, 'max_neg': 0, 'delay': 0}

    count    = sum(1 for v in valid if v)
    pct      = round(count / n * 100, 1)
    max_pos  = max_neg = cur_pos = cur_neg = 0

    for v in valid:
        if v:
            cur_pos += 1; cur_neg = 0
        else:
            cur_neg += 1; cur_pos = 0
        max_pos = max(max_pos, cur_pos)
        max_neg = max(max_neg, cur_neg)

    delay = 0
    for v in reversed(valid):
        if not v:
            delay += 1
        else:
            break

    return {'pct': pct, 'count': count, 'total': n,
            'max_pos': max_pos, 'max_neg': max_neg, 'delay': delay}

def compute_stats(matches_asc):
    """
    matches_asc: list of dicts sorted by sort_date ASC
    Returns full stats dict for the frontend.
    """
    if not matches_asc:
        return {'total': 0}

    def M(fn):
        return mkt_stats([fn(m) for m in matches_asc])

    fg_has = [m for m in matches_asc if m.get('fg_result')]

    # Stagioni presenti
    seasons = {}
    for m in matches_asc:
        s = m.get('season', '')
        seasons[s] = seasons.get(s, 0) + 1

    # Avg minute primo gol
    mins = [m['first_goal_min'] for m in matches_asc
            if m.get('first_goal_min') is not None]
    avg_min = round(sum(mins)/len(mins), 1) if mins else 0

    # Distribuzione per minuto (1ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ16)
    dist = {str(i): 0 for i in range(1, 17)}
    for mn in mins:
        k = str(min(mn, 16))
        if k in dist:
            dist[k] += 1

    return {
        'total':      len(matches_asc),
        'seasons':    dict(sorted(seasons.items())),
        'avg_min':    avg_min,
        'min_dist':   dist,

        # Gol totali
        'over_15':   M(lambda m: m['total_goals'] > 1),
        'over_25':   M(lambda m: m['total_goals'] > 2),
        'over_35':   M(lambda m: m['total_goals'] > 3),
        'over_45':   M(lambda m: m['total_goals'] > 4),

        # BTTS
        'btts':      M(lambda m: bool(m['btts'])),
        'no_btts':   M(lambda m: not bool(m['btts'])),

        # Risultato
        'res_1':     M(lambda m: m['result'] == '1'),
        'res_x':     M(lambda m: m['result'] == 'X'),
        'res_2':     M(lambda m: m['result'] == '2'),

        # Gol casa / ospite
        'home_gol':  M(lambda m: m['ft_home'] > 0),
        'away_gol':  M(lambda m: m['ft_away'] > 0),

        # 1ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ° Tempo
        'ht_ov05':   M(lambda m: m['ht_goals'] > 0),
        'ht_ov15':   M(lambda m: m['ht_goals'] > 1),

        # 2ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ° Tempo
        'st_ov05':   M(lambda m: m['st_goals'] > 0),
        'st_ov15':   M(lambda m: m['st_goals'] > 1),

        # Primo gol (solo partite con fg_result)
        'fg_win':    mkt_stats([True  if m['fg_result']=='win'  else
                                (False if m['fg_result'] else None)
                                for m in matches_asc]),
        'fg_loss':   mkt_stats([True  if m['fg_result']=='loss' else
                                (False if m['fg_result'] else None)
                                for m in matches_asc]),
        'fg_draw':   mkt_stats([True  if m['fg_result']=='draw' else
                                (False if m['fg_result'] else None)
                                for m in matches_asc]),
        'fg_home_first': mkt_stats([True  if m['first_goal_team']=='home' else
                                    (False if m['first_goal_team'] else None)
                                    for m in matches_asc]),
        'fg_away_first': mkt_stats([True  if m['first_goal_team']=='away' else
                                    (False if m['first_goal_team'] else None)
                                    for m in matches_asc]),
    }

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ Live polling state ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
live_store     = {'fixtures': [], 'updated_at': 0, 'error': None}
archive_log    = []          # partite archiviate di recente
live_tracking  = {}          # fid ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ {'status','score_home','score_away','first_goal_min','first_goal_team'}
_lock          = threading.Lock()

def api_get(path, params=None):
    url = API_BASE + path
    hdrs = {'x-apisports-key': API_KEY}
    if HAS_REQUESTS:
        r = req_lib.get(url, params=params, headers=hdrs, timeout=15)
        return r.json()
    if params:
        url += '?' + urllib.parse.urlencode(params)
    rq = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(rq, timeout=15) as resp:
        return json.loads(resp.read())

def fetch_first_goal(fixture_id):
    """Ritorna (team, minute) del primo gol della partita"""
    try:
        data   = api_get('/fixtures/events', {'fixture': fixture_id})
        events = data.get('response', [])
        goals  = [
            e for e in events
            if e.get('type') == 'Goal'
            and e.get('detail') not in ('Missed Penalty', 'Penalty missed')
        ]
        if not goals:
            return None, None
        goals.sort(key=lambda e: (e.get('time', {}).get('elapsed') or 999))
        first = goals[0]
        elapsed = first.get('time', {}).get('elapsed') or 0
        extra   = first.get('time', {}).get('extra') or 0
        minute  = elapsed + extra
        home_name = ''   # verrÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ  confrontato con il nome squadra di casa dalla partita
        return first.get('team', {}).get('name', ''), minute
    except Exception as e:
        return None, None

def build_goals_html(events, home_name):
    goals = [
        e for e in events
        if e.get('type') == 'Goal'
        and e.get('detail') not in ('Missed Penalty', 'Penalty missed')
    ]
    goals.sort(key=lambda e: e.get('time', {}).get('elapsed') or 0)
    parts = []
    for g in goals:
        el  = g.get('time', {}).get('elapsed') or 0
        ext = g.get('time', {}).get('extra')
        ms  = f"{el}+{ext}'" if ext else f"{el}'"
        is_away = g.get('team', {}).get('name', '') != home_name
        parts.append(f'<span class="away-goal">{ms}</span>' if is_away else ms)
    return ', '.join(parts)

def archive_match_to_db(fx_data, events):
    lid = fx_data['league']['id']
    rows = query("SELECT id FROM leagues WHERE id=?", (lid,))
    if not rows:
        return False

    goals = [
        e for e in events
        if e.get('type') == 'Goal'
        and e.get('detail') not in ('Missed Penalty', 'Penalty missed')
    ]
    if not goals:
        return False
    goals.sort(key=lambda e: e.get('time', {}).get('elapsed') or 999)
    fg_min = (goals[0].get('time', {}).get('elapsed') or 0) + (goals[0].get('time', {}).get('extra') or 0)
    if fg_min > 16:
        return False

    fx     = fx_data['fixture']
    teams  = fx_data['teams']
    score  = fx_data['score']
    gl     = fx_data['goals']

    dt       = datetime.fromisoformat(fx['date'].replace('Z', '+00:00'))
    date_str = dt.strftime('%d/%m/%Y')
    time_str = dt.strftime('%H:%M')
    season   = str(fx_data['league']['season'])
    home     = teams['home']['name']
    away     = teams['away']['name']

    ht_h = score['halftime']['home']  or 0
    ht_a = score['halftime']['away']  or 0
    ft_h = gl['home'] or 0
    ft_a = gl['away'] or 0
    st_h = ft_h - ht_h
    st_a = ft_a - ht_a

    total_goals = ft_h + ft_a
    ht_goals    = ht_h + ht_a
    st_goals    = st_h + st_a
    btts        = 1 if (ft_h > 0 and ft_a > 0) else 0

    if ft_h > ft_a:   result = '1'
    elif ft_h < ft_a: result = '2'
    else:             result = 'X'

    fg_team_name = goals[0].get('team', {}).get('name', '')
    fg_team      = 'home' if fg_team_name == home else 'away'
    fg_result    = ('win'  if (fg_team=='home' and ft_h>ft_a) or (fg_team=='away' and ft_a>ft_h)
                    else 'loss' if (fg_team=='home' and ft_h<ft_a) or (fg_team=='away' and ft_a<ft_h)
                    else 'draw')

    goals_html = build_goals_html(events, home)
    goals_text = re.sub(r'<[^>]+>', '', goals_html)
    sort_date  = f"{dt.strftime('%Y%m%d')}"

    execute("""
        INSERT INTO matches (
            league_id, season, date_str, sort_date, time_str,
            home_team, away_team,
            ht_home, ht_away, st_home, st_away, ft_home, ft_away,
            total_goals, ht_goals, st_goals, btts, result,
            goals_html, goals_text,
            first_goal_min, first_goal_team, fg_result, is_archived
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)
    """, (lid, season, date_str, sort_date, time_str,
          home, away,
          ht_h, ht_a, st_h, st_a, ft_h, ft_a,
          total_goals, ht_goals, st_goals, btts, result,
          goals_html, goals_text, fg_min, fg_team, fg_result))

    entry = {
        'ts': datetime.now().strftime('%d/%m/%Y %H:%M'),
        'league_id':   lid,
        'league_name': query("SELECT name FROM leagues WHERE id=?", (lid,))[0]['name'],
        'home': home, 'away': away,
        'final': f"{ft_h}-{ft_a}",
        'first_min': fg_min,
    }
    with _lock:
        archive_log.append(entry)
    print(f"[archive] ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ {home} vs {away} ({ft_h}-{ft_a}) ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ lega {lid} ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ 1ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ° gol min {fg_min}")
    return True

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ Background live poller ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
def poll_once():
    """Esegue un singolo ciclo di polling. PuÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ² essere chiamato anche manualmente."""
    leagues_ids = set(
        r['id'] for r in query("SELECT id FROM leagues")
    )
    try:
        from odds_logger import LEAGUE_WHITELIST as _WL
        _tracking_ids = leagues_ids | _WL
    except Exception:
        _tracking_ids = leagues_ids

    data     = api_get('/fixtures', {'live': 'all'})
    errors   = data.get('errors', {})
    if errors:
        raise Exception(f"API errors: {errors}")

    fixtures = data.get('response', [])
    print(f"[poll] API live=all: {len(fixtures)} partite totali da API")

    current_ids = set()
    live_now    = []

    for fx in fixtures:
        lid = fx['league']['id']
        if lid not in _tracking_ids:
            continue

        fid   = fx['fixture']['id']
        home  = fx['teams']['home']['name']
        away  = fx['teams']['away']['name']
        sc_h  = fx['goals']['home'] or 0
        sc_a  = fx['goals']['away'] or 0
        total = sc_h + sc_a

        current_ids.add(fid)
        prev = live_tracking.get(fid, {})

        fg_min  = prev.get('first_goal_min')
        fg_team = prev.get('first_goal_team')
        qualifies = prev.get('qualifies', None)

        # Se c'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¨ un nuovo gol e non conosciamo ancora il primo gol
        if total > 0 and fg_min is None:
            fg_team_name, fg_min = fetch_first_goal(fid)
            if fg_team_name is not None:
                fg_team = 'home' if fg_team_name == home else 'away'
            qualifies = fg_min is not None and fg_min <= 16
            print(f"[poll] {home} vs {away} (lega {lid}): 1ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ° gol min {fg_min} team={fg_team} qualifies={qualifies}")

        live_tracking[fid] = {
            'status':           fx['fixture']['status']['short'],
            'score_home':       sc_h,
            'score_away':       sc_a,
            'first_goal_min':   fg_min,
            'first_goal_team':  fg_team,
            'qualifies':        qualifies,
        }

        if lid in leagues_ids:
            live_now.append({
                'id':            fid,
                'minute':        fx['fixture']['status']['elapsed'] or 0,
                'status':        fx['fixture']['status']['short'],
                'home':          home,
                'away':          away,
                'league_id':     lid,
                'league_name':   fx['league']['name'],
                'country':       fx['league']['country'],
                'score_home':    sc_h,
                'score_away':    sc_a,
                'ht_home':       fx['score']['halftime']['home'],
                'ht_away':       fx['score']['halftime']['away'],
                'first_goal_min':  fg_min,
                'first_goal_team': fg_team,
                'qualifies':       qualifies,
            })

    with _lock:
        live_store['fixtures']   = live_now
        live_store['updated_at'] = int(time.time())
        live_store['error']      = None

    print(f"[poll] ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ {len(live_now)} partite nei nostri campionati")

    # Partite che erano live e ora non lo sono piÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¹ ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ archivia
    for fid, trk in list(live_tracking.items()):
        if fid in current_ids:
            continue
        if trk.get('status') in ('FT', 'AET', 'PEN'):
            continue
        if trk.get('status') not in ('NS', 'PST', 'CANC', 'ABD', None):
            try:
                det = api_get('/fixtures', {'id': fid})
                fxs = det.get('response', [])
                if fxs and fxs[0]['fixture']['status']['short'] in ('FT', 'AET', 'PEN'):
                    evs = api_get('/fixtures/events', {'fixture': fid})
                    archive_match_to_db(fxs[0], evs.get('response', []))
                    live_tracking[fid]['status'] = 'FT'
            except Exception as e:
                print(f"[poll] Errore archivio {fid}: {e}")


# poll_loop() RIMOSSO (2026-10-26): era il loop del poller legacy in background.
# La cattura live gira sul pipeline a tick (vedi predictions_settlement._refresh_live_eg).
# poll_once() qui sopra resta solo per /api/force-poll (uso manuale).

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ API Routes ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ

@app.route('/')
def index():
    resp = send_from_directory('templates', 'index.html')
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp

@app.route('/api/leagues')
def api_leagues():
    rows = query("""
        SELECT l.id, l.name,
               COUNT(m.id) AS match_count
        FROM leagues l
        LEFT JOIN matches m ON m.league_id = l.id
        GROUP BY l.id
        ORDER BY l.name
    """)
    return jsonify(rows)

@app.route('/api/leagues/<int:lid>')
def api_league_detail(lid):
    info = query("SELECT id, name FROM leagues WHERE id=?", (lid,))
    if not info:
        return jsonify({'error': 'Not found'}), 404

    # Ultimi 30 per la tabella (desc) dal football.db (storico profondo da HTML)
    recent = query("""
        SELECT season, date_str, time_str, home_team, away_team,
               ht_home, ht_away, st_home, st_away, ft_home, ft_away,
               total_goals, btts, result, goals_html, goals_text,
               q1, qx, q2, first_goal_min, first_goal_team, fg_result
        FROM matches WHERE league_id=?
        ORDER BY sort_date DESC, time_str DESC
        LIMIT 30
    """, (lid,))

    # Top-up da Turso predictions_log (match recenti raccolti dall'app via api-sports,
    # senza n8n) cosi' lo storico resta aggiornato anche se gli HTML sono fermi.
    turso_recent = []
    try:
        import predictions_settlement as _pset
        _tl = _pset._turso_select_rows(
            "SELECT season, date_utc, home_team_name, away_team_name, "
            "ht_home, ht_away, ft_home, ft_away, first_goal_minute, "
            "first_goal_team_id, home_team_id, away_team_id "
            "FROM predictions_log WHERE league_id = ? AND ft_home IS NOT NULL "
            "AND first_goal_minute IS NOT NULL AND first_goal_minute <= 16 "  # solo early-goal: lo storico legacy e' <=16'
            "ORDER BY date_utc DESC LIMIT 40", [lid]) or []
        for _r in _tl:
            _dd = (_r.get('date_utc') or '')[:10]  # YYYY-MM-DD
            _dstr = (_dd[8:10] + '/' + _dd[5:7] + '/' + _dd[0:4]) if len(_dd) == 10 else ''
            _fh, _fa = _r.get('ft_home'), _r.get('ft_away')
            _hh, _ha = _r.get('ht_home'), _r.get('ht_away')
            _fgid = _r.get('first_goal_team_id')
            _fgt = None
            if _fgid is not None:
                _fgt = 'home' if _fgid == _r.get('home_team_id') else ('away' if _fgid == _r.get('away_team_id') else None)
            turso_recent.append({
                'season': _r.get('season'), 'date_str': _dstr, 'time_str': '',
                'home_team': _r.get('home_team_name'), 'away_team': _r.get('away_team_name'),
                'ht_home': _hh, 'ht_away': _ha,
                'st_home': (_fh - _hh) if (_fh is not None and _hh is not None) else None,
                'st_away': (_fa - _ha) if (_fa is not None and _ha is not None) else None,
                'ft_home': _fh, 'ft_away': _fa,
                'total_goals': (_fh + _fa) if (_fh is not None and _fa is not None) else None,
                'btts': None, 'result': None, 'goals_html': '', 'goals_text': '',
                'q1': None, 'qx': None, 'q2': None,
                'first_goal_min': _r.get('first_goal_minute'), 'first_goal_team': _fgt, 'fg_result': None,
            })
    except Exception:
        turso_recent = []

    def _rec_key(_r):
        _p = (_r.get('date_str') or '').split('/')
        return (_p[2] + _p[1].zfill(2) + _p[0].zfill(2)) if len(_p) == 3 else '00000000'
    def _rec_dedup(_r):
        return ((_r.get('home_team') or '').strip().lower() + '|'
                + (_r.get('away_team') or '').strip().lower() + '|' + _rec_key(_r))
    _merged, _seen = [], set()
    for _r in (turso_recent + recent):  # Turso prima: su un duplicato vince il dato live
        _k = _rec_dedup(_r)
        if _k in _seen:
            continue
        _seen.add(_k)
        _merged.append(_r)
    _merged.sort(key=_rec_key, reverse=True)
    recent = _merged[:30]

    # Tutte per le statistiche (asc)
    all_m = query("""
        SELECT total_goals, ht_goals, st_goals, btts, result,
               ft_home, ft_away, first_goal_min, first_goal_team, fg_result,
               season, sort_date
        FROM matches WHERE league_id=?
        ORDER BY sort_date ASC, time_str ASC
    """, (lid,))

    stats = compute_stats(all_m)

    # Stagioni disponibili per il filtro
    seasons = sorted({m['season'] for m in all_m}, reverse=True)

    # Formatta recent per il frontend (aggiungi stringhe score)
    for r in recent:
        r['ht']    = f"{r['ht_home']}-{r['ht_away']}"
        r['ht2']   = f"{r['st_home']}-{r['st_away']}"
        r['final'] = f"{r['ft_home']}-{r['ft_away']}"

    return jsonify({
        'id':      lid,
        'name':    info[0]['name'],
        'stats':   stats,
        'recent':  recent,
        'seasons': seasons,
    })

# ---- Streaks (serie consecutive): logica riusabile per lega e per il radar ----
_STREAK_MARKETS = ['1', 'X', '2', 'BTTS', 'Gol Casa', 'Gol Ospite',
                   'Over 1.5', 'Over 2.5', 'Over 3.5', 'Over 4.5']
# 'Over 0.5' solo nel 2T (ST): in FT/HT c'e' sempre il gol early (<=16') -> ~100% degenere.
_STREAK_MARKETS_ST = ['1', 'X', '2', 'BTTS', 'Gol Casa', 'Gol Ospite', 'Over 0.5',
                      'Over 1.5', 'Over 2.5', 'Over 3.5', 'Over 4.5']
_STREAK_PERIODS = {'FT': ('ft_home', 'ft_away'),
                   'HT': ('ht_home', 'ht_away'),
                   'ST': ('st_home', 'st_away')}


def _streak_market_hits(h, a):
    tot = h + a
    return {
        '1': h > a, 'X': h == a, '2': h < a,
        'BTTS': h > 0 and a > 0,
        'Gol Casa': h > 0, 'Gol Ospite': a > 0,
        'Over 0.5': tot > 0, 'Over 1.5': tot > 1, 'Over 2.5': tot > 2,
        'Over 3.5': tot > 3, 'Over 4.5': tot > 4,
    }


def _compute_streaks(rows):
    """Per periodo (FT/HT/ST) e mercato: base_rate, max_pos/max_neg (record striscia+/ritardo),
    cur_dir/cur_len (striscia in corso). rows ordinate cronologicamente ASC."""
    out = {}
    for pkey, (kh, ka) in _STREAK_PERIODS.items():
        mkts = _STREAK_MARKETS_ST if pkey == 'ST' else _STREAK_MARKETS
        seqs = {mk: [] for mk in mkts}
        for m in rows:
            h, a = m[kh], m[ka]
            if h is None or a is None:
                continue
            hh = _streak_market_hits(h, a)
            for mk in mkts:
                seqs[mk].append(1 if hh[mk] else 0)
        pdata = []
        for mk in mkts:
            s = seqs[mk]
            tot = len(s)
            won = sum(s)
            base = round(100.0 * won / tot, 1) if tot else 0.0
            maxpos = maxneg = cp = cn = 0
            for v in s:
                if v:
                    cp += 1
                    cn = 0
                    if cp > maxpos:
                        maxpos = cp
                else:
                    cn += 1
                    cp = 0
                    if cn > maxneg:
                        maxneg = cn
            cur_dir, cur_len = None, 0
            if s:
                last = s[-1]
                cur_dir = 'pos' if last else 'neg'
                k = len(s) - 1
                while k >= 0 and s[k] == last:
                    cur_len += 1
                    k -= 1
            pdata.append({'market': mk, 'total': tot, 'base_rate': base,
                          'max_pos': maxpos, 'max_neg': maxneg,
                          'cur_dir': cur_dir, 'cur_len': cur_len})
        out[pkey] = pdata
    return out


@app.route('/api/leagues/<int:lid>/streaks')
def api_league_streaks(lid):
    info = query("SELECT id, name FROM leagues WHERE id=?", (lid,))
    if not info:
        return jsonify({'error': 'Not found'}), 404
    rows = query("""
        SELECT ht_home, ht_away, st_home, st_away, ft_home, ft_away
        FROM matches WHERE league_id=?
        ORDER BY sort_date ASC, time_str ASC
    """, (lid,))
    return jsonify({'id': lid, 'name': info[0]['name'],
                    'matches': len(rows), 'periods': _compute_streaks(rows)})


_RADAR_CACHE = {'ts': 0, 'data': None}


@app.route('/api/streaks-radar')
def api_streaks_radar():
    """Radar cross-lega: per ogni lega/mercato/periodo, quanto la striscia in corso
    (ritardo o positiva) e' vicina al record storico. In cache 10 min (memory-safe:
    una lega alla volta, si tiene solo il riassunto)."""
    import time as _t
    now = _t.time()
    if _RADAR_CACHE['data'] and (now - _RADAR_CACHE['ts'] < 600):
        return jsonify(_RADAR_CACHE['data'])
    entries = []
    for lg in query("SELECT id, name FROM leagues"):
        rows = query("""
            SELECT ht_home, ht_away, st_home, st_away, ft_home, ft_away
            FROM matches WHERE league_id=?
            ORDER BY sort_date ASC, time_str ASC
        """, (lg['id'],))
        if not rows:
            continue
        for pkey, pdata in _compute_streaks(rows).items():
            for mk in pdata:
                if mk['total'] < 30:          # serve abbastanza storico per un record affidabile
                    continue
                cur_dir = mk['cur_dir']
                cur_len = mk['cur_len'] or 0
                record = mk['max_pos'] if cur_dir == 'pos' else mk['max_neg']
                if not record or cur_len < 1:
                    continue
                entries.append({
                    'league_id': lg['id'], 'league': lg['name'], 'period': pkey,
                    'market': mk['market'], 'base_rate': mk['base_rate'],
                    'dir': cur_dir, 'cur': cur_len, 'record': record,
                    'vicinanza': round(100.0 * cur_len / record), 'total': mk['total'],
                })
    entries.sort(key=lambda e: -e['vicinanza'])
    data = {'entries': entries, 'generated': int(now), 'n': len(entries)}
    _RADAR_CACHE['ts'] = now
    _RADAR_CACHE['data'] = data
    return jsonify(data)

@app.route('/api/live')
def api_live():
    with _lock:
        return jsonify(live_store)

@app.route('/api/archive-log')
def api_archive_log():
    with _lock:
        return jsonify(archive_log[-100:])

@app.route('/api/reload', methods=['POST'])
def api_reload():
    """Ricarica un campionato dal DB (utile dopo archivio)"""
    return jsonify({'ok': True})

@app.route('/api/force-poll', methods=['POST'])
def api_force_poll():
    """Forza un ciclo di polling immediato in background"""
    def do_poll():
        try:
            poll_once()
        except Exception as e:
            print(f"[force-poll] Errore: {e}")
    t = threading.Thread(target=do_poll, daemon=True)
    t.start()
    return jsonify({'ok': True, 'msg': 'Poll avviato'})

@app.route('/api/debug-live')
def api_debug_live():
    """Ritorna il raw API response per debug (solo live=all)"""
    try:
        data = api_get('/fixtures', {'live': 'all'})
        fixtures = data.get('response', [])
        leagues_ids = set(r['id'] for r in query("SELECT id FROM leagues"))
        result = []
        for fx in fixtures:
            lid = fx['league']['id']
            result.append({
                'id': fx['fixture']['id'],
                'league_id': lid,
                'league_name': fx['league']['name'],
                'country': fx['league']['country'],
                'home': fx['teams']['home']['name'],
                'away': fx['teams']['away']['name'],
                'score': f"{fx['goals']['home'] or 0}-{fx['goals']['away'] or 0}",
                'minute': fx['fixture']['status']['elapsed'],
                'status': fx['fixture']['status']['short'],
                'in_our_db': lid in leagues_ids,
            })
        return jsonify({'total': len(result), 'fixtures': result,
                        'errors': data.get('errors', {}),
                        'remaining': data.get('response', []) and data.get('paging', {})})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ SSE per aggiornamenti push ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
@app.route('/api/events')
def api_events():
    """Server-Sent Events: invia aggiornamenti live ogni 30s"""
    def stream():
        last_count = 0
        while True:
            with _lock:
                current = live_store.copy()
                a_count = len(archive_log)
            payload = json.dumps({
                'live':     current,
                'archived': archive_log[-5:] if a_count > last_count else [],
            })
            yield f"data: {payload}\n\n"
            last_count = a_count
            time.sleep(30)

    return Response(stream(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache',
                             'X-Accel-Buffering': 'no'})

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ Health check per Render ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
@app.route('/health')
def health():
    leagues = query("SELECT COUNT(*) AS n FROM leagues")[0]['n']
    matches = query("SELECT COUNT(*) AS n FROM matches")[0]['n']
    return jsonify({'status': 'ok', 'leagues': leagues, 'matches': matches})

# ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ Avvio ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ
def tables_exist():
    try:
        conn = get_db()
        conn.execute("SELECT 1 FROM leagues LIMIT 1")
        conn.close()
        return True
    except Exception:
        return False

def init_db():
    """Decomprime football.db.gz se necessario (per Render/cloud)"""
    gz_path = DB_PATH.parent / 'football.db.gz'
    if not DB_PATH.exists() and gz_path.exists():
        import gzip, shutil
        print("  Decompressione football.db.gz...")
        with gzip.open(gz_path, 'rb') as f_in:
            with open(DB_PATH, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        print(f"  ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ football.db ripristinato ({DB_PATH.stat().st_size // 1024} KB)")
    # Aggiunge colonna fixture_id se non esiste
    try:
        execute("ALTER TABLE matches ADD COLUMN fixture_id INTEGER")
    except Exception:
        pass
    # WAL: lettori e scrittori non si bloccano piu' a vicenda -> evita
    # "database is locked" tra l'archiver (scrive) e le query pesanti (leggono).
    # journal_mode=WAL e' persistente nel file, quindi vale per TUTTE le connessioni.
    try:
        _c = sqlite3.connect(DB_PATH, timeout=15)
        _c.execute("PRAGMA journal_mode=WAL")
        _c.execute("PRAGMA synchronous=NORMAL")
        _c.close()
    except Exception as _e:
        print("  WAL setup skipped:", _e)

# Eseguito sia da gunicorn che da python app.py
init_db()

ml.register(app, query)

# Avvia thread polling (gunicorn workers=1, threads=4 ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ OK)
# Poller legacy RITIRATO (2026-10-26): il thread di polling in background e' stato
# rimosso. La cattura live early-goal gira sul pipeline a tick (cron-job.org ->
# /api/live-earlygoal-tick -> _refresh_live_eg in predictions_settlement, con chiave
# APISPORTS_KEY). poll_once() resta solo come strumento MANUALE (/api/force-poll):
# non parte piu' da solo, quindi non consuma richieste ne' duplica il pipeline nuovo.
# (thread poll_loop rimosso)

def _try_reenable_cron():
    """Prova a riattivare il job notifiche su cron-job.org via API. Attivo SOLO se
    CRONJOB_API_KEY e CRON_NOTIFY_JOB_ID sono impostati come env var. True se riuscito."""
    import os as _o, json as _j, urllib.request as _u
    key = _o.getenv('CRONJOB_API_KEY', '')
    jid = _o.getenv('CRON_NOTIFY_JOB_ID', '')
    if not key or not jid:
        return None   # non configurato
    try:
        req = _u.Request('https://api.cron-job.org/jobs/' + jid,
                         data=_j.dumps({'job': {'enabled': True}}).encode(), method='PATCH')
        req.add_header('Authorization', 'Bearer ' + key)
        req.add_header('Content-Type', 'application/json')
        with _u.urlopen(req, timeout=15) as r:
            return getattr(r, 'status', 200) in (200, 204)
    except Exception:
        return False

# Backup notifiche: se il cron esterno smette di chiamare /api/live-earlygoal-tick
# (es. cron-job.org disabilita il job dopo dei 503), l'app le invia da sola E ti avvisa
# su Telegram (una volta) provando a riattivare il cron. Agisce SOLO quando l'ultimo tick
# del cron ESTERNO e' vecchio (>7 min); il backup e' throttlato a ~5 min = niente API extra.
def _notify_watchdog_loop():
    import time as _t
    import predictions_settlement as _ps
    boot = _t.time()
    alerted = False
    last_backup = 0.0
    while True:
        _t.sleep(150)
        try:
            now = _t.time()
            # Grace period dopo il boot: ogni deploy riavvia l'app e azzera il timer del tick.
            # Aspetta che il cron esterno abbia avuto ~2 giri (13 min) prima di poter allarmare,
            # cosi' i deploy non fanno scattare falsi "cron fermo".
            if now - boot < 780:
                continue
            cron_down = (now - getattr(_ps, '_LAST_TICK_TS', 0)) > 600   # 10 min senza tick del cron esterno
            if cron_down:
                if now - last_backup >= 285:          # non piu' spesso del cron esterno (~5 min)
                    last_backup = now
                    _ps._refresh_live_eg(send_telegram=True)
                if not alerted:                        # avvisa UNA volta + prova a riattivare il cron
                    alerted = True
                    ok = _try_reenable_cron()
                    coda = ("Ho riattivato il job in automatico." if ok is True
                            else ("Riattivazione automatica fallita, riattivalo su cron-job.org." if ok is False
                                  else "Riattivalo su cron-job.org."))
                    _ps._send_telegram("⚠️ Cron notifiche FERMO da oltre 10 min. "
                                       "Backup interno attivo (uso io le API al posto suo). " + coda)
            else:
                if alerted:                            # il cron esterno e' ripartito
                    alerted = False
                    _ps._send_telegram("✅ Cron notifiche di nuovo attivo. Backup disattivato.")
        except Exception as _e:
            print("[notify-watchdog] err:", str(_e)[:150])

_notify_thread = threading.Thread(target=_notify_watchdog_loop, daemon=True)
_notify_thread.start()


# ── INGEST ENDPOINT ────────────────────────────────────────────────────────────────────────────
def _build_goals_html_ingest(goals):
    parts = []
    for g in goals:
        team = g.get("team", "home")
        minute = g.get("min", g.get("minute", g.get("elapsed", 0)))
        player = g.get("player", g.get("scorer", "N/D"))
        side = "home" if team in ("home", "casa") else "away"
        parts.append(f'<span class="goal-{side}">{minute}\' {player}</span>')
    return " ".join(parts)

def _build_goals_text_ingest(goals):
    parts = []
    for g in goals:
        team = g.get("team", "home")
        minute = g.get("min", g.get("minute", g.get("elapsed", 0)))
        player = g.get("player", g.get("scorer", "N/D"))
        side = "H" if team in ("home", "casa") else "A"
        parts.append(f"{minute}' {player} ({side})")
    return ", ".join(parts)

def _fg_result_ingest(fg_team, ft_home, ft_away):
    if fg_team == "home":
        if ft_home > ft_away: return "W"
        elif ft_home == ft_away: return "D"
        else: return "L"
    else:
        if ft_away > ft_home: return "W"
        elif ft_away == ft_home: return "D"
        else: return "L"

@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    expected_token = os.environ.get("INGEST_TOKEN", "")
    received_token = request.headers.get("X-Ingest-Token", "")
    if not expected_token:
        return jsonify({"error": "INGEST_TOKEN not set"}), 500
    if not hmac.compare_digest(received_token, expected_token):
        return jsonify({"error": "unauthorized"}), 401

    data = request.get_json(force=True) or {}

    required = ["league_id", "league_name", "season", "date_str",
                "home_team", "away_team", "ft_home", "ft_away",
                "first_goal_min", "first_goal_team"]
    for field in required:
        if data.get(field) is None:
            return jsonify({"error": f"missing field: {field}"}), 400

    fg_min = int(data["first_goal_min"])
    if fg_min > 16:
        return jsonify({"error": "first_goal_min must be <= 16"}), 400

    fixture_id = data.get("fixture_id")
    if fixture_id:
        existing = query("SELECT id FROM matches WHERE fixture_id=?", (int(fixture_id),))
        if existing:
            return jsonify({"ok": True, "inserted": False, "reason": "duplicate"})

    league_id  = int(data["league_id"])
    league_name = str(data["league_name"])
    season     = int(data["season"])
    date_str   = str(data["date_str"])
    time_str   = str(data.get("time_str", ""))
    home_team  = str(data["home_team"])
    away_team  = str(data["away_team"])
    ht_home    = int(data.get("ht_home", 0))
    ht_away    = int(data.get("ht_away", 0))
    ft_home    = int(data["ft_home"])
    ft_away    = int(data["ft_away"])
    st_home    = ft_home - ht_home
    st_away    = ft_away - ht_away
    total_goals = ft_home + ft_away
    ht_goals   = ht_home + ht_away
    st_goals   = st_home + st_away
    btts       = 1 if ft_home > 0 and ft_away > 0 else 0
    result     = "H" if ft_home > ft_away else ("D" if ft_home == ft_away else "A")
    fg_team    = str(data["first_goal_team"])
    fg_result  = _fg_result_ingest(fg_team, ft_home, ft_away)
    goals_list = data.get("goals", [])
    goals_html = _build_goals_html_ingest(goals_list)
    goals_text = _build_goals_text_ingest(goals_list)

    try:
        from datetime import datetime as _dt
        dt = _dt.strptime(f"{date_str} {time_str or '00:00'}", "%Y-%m-%d %H:%M")
        sort_date = dt.strftime("%Y%m%d%H%M")
    except Exception:
        sort_date = date_str.replace("-", "") + "0000"

    existing_league = query("SELECT id FROM leagues WHERE id=?", (league_id,))
    if not existing_league:
        try:
            execute("INSERT OR IGNORE INTO leagues (id, name) VALUES (?,?)", (league_id, league_name))
        except Exception:
            pass

    execute("""
        INSERT INTO matches (
            fixture_id, league_id, season, date_str, sort_date, time_str,
            home_team, away_team, ht_home, ht_away, st_home, st_away,
            ft_home, ft_away, total_goals, ht_goals, st_goals,
            btts, result, goals_html, goals_text,
            first_goal_min, first_goal_team, fg_result, is_archived
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)
    """, (fixture_id, league_id, season, date_str, sort_date, time_str,
          home_team, away_team, ht_home, ht_away, st_home, st_away,
          ft_home, ft_away, total_goals, ht_goals, st_goals,
          btts, result, goals_html, goals_text,
          fg_min, fg_team, fg_result))

    return jsonify({"ok": True, "inserted": True,
                    "match": f"{home_team} {ft_home}-{ft_away} {away_team}"})

@app.route("/api/earlygoal-sync")
def api_earlygoal_sync():
    """Archiviatore: prende le partite finite di recente (ultimi 2 giorni) dei
    campionati monitorati, filtra il 1o gol <=16', le inserisce nel DB vivo
    (display istantaneo) e ne restituisce le righe gol-16min per la persistenza
    su data/. Protetto con TICK_AUTH_TOKEN (riusa il segreto del cron esistente)."""
    import urllib.request as _u, urllib.parse as _up, datetime as _dt
    tok = request.args.get("token", "") or request.headers.get("X-Tick-Token", "")
    expected = os.environ.get("TICK_AUTH_TOKEN", "")
    if not expected or tok != expected:
        return jsonify({"error": "unauthorized"}), 401
    key = os.environ.get("APISPORTS_KEY", "")
    if not key:
        return jsonify({"error": "APISPORTS_KEY not set"}), 500

    def _af(path, params):
        url = "https://v3.football.api-sports.io" + path + "?" + _up.urlencode(params)
        for attempt in range(4):
            try:
                req = _u.Request(url, headers={"x-apisports-key": key})
                with _u.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if data.get("errors"):        # rate-limit/quota -> backoff e ritenta
                    time.sleep(2 * (attempt + 1))
                    continue
                return data
            except Exception:
                time.sleep(2 * (attempt + 1))
        return {"response": []}

    monitored = set(r["id"] for r in query("SELECT id FROM leagues"))
    names = {r["id"]: r["name"] for r in query("SELECT id, name FROM leagues")}
    today = _dt.datetime.utcnow().date()
    _dparam = (request.args.get("date") or "").strip()
    if len(_dparam) == 10 and _dparam[4] == "-" and _dparam[7] == "-":
        dates = [_dparam]              # recupero mirato: una data specifica (YYYY-MM-DD)
    else:
        dates = [(today - _dt.timedelta(days=d)).strftime("%Y-%m-%d") for d in (0, 1)]

    added = []
    checked = 0
    seen = set()
    # cache "gia' controllate e NON early-goal": senza questa, le partite finite che
    # non passano il filtro (1o gol >16') non vengono mai salvate -> ad ogni run si
    # rifarebbe /fixtures/events per ognuna; girando ogni 10 min nei picchi il costo
    # api esplode. Qui le ricordiamo cosi' l'events si chiama 1 volta sola per partita.
    try:
        execute("CREATE TABLE IF NOT EXISTS eg_sync_skip (fixture_id INTEGER PRIMARY KEY, ts INTEGER)")
        execute("DELETE FROM eg_sync_skip WHERE ts < ?", (int(time.time()) - 3 * 86400,))
    except Exception:
        pass
    try:
        skip = set(r["fixture_id"] for r in query("SELECT fixture_id FROM eg_sync_skip"))
    except Exception:
        skip = set()
    for ds_api in dates:
        for f in _af("/fixtures", {"date": ds_api}).get("response", []):
            lg = f.get("league") or {}
            lid = lg.get("id")
            if lid not in monitored:
                continue
            st = ((f.get("fixture") or {}).get("status") or {}).get("short")
            if st not in ("FT", "AET", "PEN"):
                continue
            g = f.get("goals") or {}
            fth, fta = g.get("home"), g.get("away")
            if fth is None or fta is None or (fth + fta) == 0:
                continue
            fid = (f.get("fixture") or {}).get("id")
            if fid in seen or fid in skip:
                continue
            seen.add(fid)
            teams = f.get("teams") or {}
            home = (teams.get("home") or {}).get("name")
            away = (teams.get("away") or {}).get("name")
            htid = (teams.get("home") or {}).get("id")
            dd = (f.get("fixture") or {}).get("date") or ""
            if len(dd) < 10:
                continue
            date_disp = "%s/%s/%s" % (dd[8:10], dd[5:7], dd[0:4])
            if query("SELECT 1 FROM matches WHERE league_id=? AND date_str=? AND home_team=? AND away_team=? LIMIT 1",
                     (lid, date_disp, home, away)):
                continue
            checked += 1
            ev = _af("/fixtures/events", {"fixture": fid}).get("response", [])
            goals = []
            for e in ev:
                if e.get("type") != "Goal":
                    continue
                t = e.get("time") or {}
                goals.append(((t.get("elapsed") or 0), (t.get("extra") or 0), (e.get("team") or {}).get("id")))
            goals.sort(key=lambda x: x[0] + x[1])
            if not goals or (goals[0][0] + goals[0][1]) > 16:
                # finita ma non early-goal: ricordala per non rifare events ai prossimi run
                try:
                    execute("INSERT OR IGNORE INTO eg_sync_skip (fixture_id, ts) VALUES (?, ?)",
                            (fid, int(time.time())))
                except Exception:
                    pass
                skip.add(fid)
                continue
            sc = (f.get("score") or {}).get("halftime") or {}
            hh, ha = sc.get("home") or 0, sc.get("away") or 0
            st_h, st_a = fth - hh, fta - ha
            total = fth + fta
            btts = 1 if (fth > 0 and fta > 0) else 0
            result = "H" if fth > fta else ("D" if fth == fta else "A")
            fgt = "home" if goals[0][2] == htid else "away"
            fg_min = goals[0][0] + goals[0][1]
            fg_result = _fg_result_ingest(fgt, fth, fta)

            def _mm(m, x):
                return (str(m) + "+" + str(x)) if x else str(m)
            gcell = ", ".join(('<span class="away-goal">' + _mm(m, x) + "'</span>") if t != htid else (_mm(m, x) + "'")
                              for m, x, t in goals)
            goals_text = ", ".join((_mm(m, x) + "'") for m, x, t in goals)
            season = lg.get("season") or int(dd[0:4] or 0)
            time_str = dd[11:16] if len(dd) >= 16 else ""
            try:
                sort_date = _dt.datetime.strptime(date_disp + " " + (time_str or "00:00"),
                                                  "%d/%m/%Y %H:%M").strftime("%Y%m%d%H%M")
            except Exception:
                sort_date = dd[0:4] + dd[5:7] + dd[8:10] + "0000"
            lname = names.get(lid) or ((lg.get("country") or "") + " - " + (lg.get("name") or ""))
            if lid not in monitored:
                try:
                    execute("INSERT OR IGNORE INTO leagues (id, name) VALUES (?,?)", (lid, lname))
                except Exception:
                    pass
            try:
                execute("""INSERT INTO matches (fixture_id, league_id, season, date_str, sort_date, time_str,
                    home_team, away_team, ht_home, ht_away, st_home, st_away, ft_home, ft_away,
                    total_goals, ht_goals, st_goals, btts, result, goals_html, goals_text,
                    first_goal_min, first_goal_team, fg_result, is_archived)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)""",
                    (fid, lid, season, date_disp, sort_date, time_str, home, away, hh, ha, st_h, st_a,
                     fth, fta, total, hh + ha, st_h + st_a, btts, result, gcell, goals_text,
                     fg_min, fgt, fg_result))
            except Exception:
                continue
            row = ("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
                   "<td>%d-%d</td><td>%d-%d</td><td>%d-%d</td><td>%s</td><td>-</td><td>-</td><td>-</td></tr>") % (
                   season, date_disp, time_str, home, away, lname, hh, ha, st_h, st_a, fth, fta, gcell)
            added.append({"league_id": lid, "row": row,
                          "label": "%s %d-%d %s (%s, 1o gol %d')" % (home, fth, fta, away, lname, fg_min)})
    return jsonify({"ok": True, "checked": checked, "added": len(added), "matches": added})

@app.route("/api/backfill-league")
def api_backfill_league():
    """Backfill storico di UN campionato per UNA stagione: scarica le partite finite
    col 1o gol <=16' e ne restituisce le RIGHE HTML (formato data/). Non scrive nel DB
    (la persistenza e' via data/ + rebuild). Usa la chiave api-sports gia' su Render.
    Protetto con TICK_AUTH_TOKEN. Una stagione per chiamata (sta nei 120s di gunicorn)."""
    import urllib.request as _u, urllib.parse as _up
    tok = request.args.get("token", "") or request.headers.get("X-Tick-Token", "")
    expected = os.environ.get("TICK_AUTH_TOKEN", "")
    if not expected or tok != expected:
        return jsonify({"error": "unauthorized"}), 401
    key = os.environ.get("APISPORTS_KEY", "")
    if not key:
        return jsonify({"error": "APISPORTS_KEY not set"}), 500
    lid = request.args.get("league", type=int)
    season = request.args.get("season", type=int)
    if not lid or not season:
        return jsonify({"error": "league e season richiesti"}), 400

    def _af(path, params):
        # robusto al rate-limit api-sports: se 'errors' non e' vuoto (limite/min o quota)
        # o c'e' un'eccezione, aspetta e riprova (niente drop silenzioso delle stagioni).
        url = "https://v3.football.api-sports.io" + path + "?" + _up.urlencode(params)
        for attempt in range(4):
            try:
                req = _u.Request(url, headers={"x-apisports-key": key})
                with _u.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if data.get("errors"):
                    time.sleep(2 * (attempt + 1))
                    continue
                return data
            except Exception:
                time.sleep(2 * (attempt + 1))
        return {"response": []}

    fixtures = _af("/fixtures", {"league": lid, "season": season}).get("response", [])
    rows = []
    league_label = None
    checked = 0
    seen = set()
    for f in fixtures:
        lg = f.get("league") or {}
        if league_label is None and (lg.get("name")):
            league_label = ((lg.get("country") or "") + " - " + (lg.get("name") or "")).strip(" -")
        st = ((f.get("fixture") or {}).get("status") or {}).get("short")
        if st not in ("FT", "AET", "PEN"):
            continue
        g = f.get("goals") or {}
        fth, fta = g.get("home"), g.get("away")
        if fth is None or fta is None or (fth + fta) == 0:
            continue
        fid = (f.get("fixture") or {}).get("id")
        if fid in seen:
            continue
        seen.add(fid)
        teams = f.get("teams") or {}
        home = (teams.get("home") or {}).get("name")
        away = (teams.get("away") or {}).get("name")
        htid = (teams.get("home") or {}).get("id")
        dd = (f.get("fixture") or {}).get("date") or ""
        if len(dd) < 10:
            continue
        date_disp = "%s/%s/%s" % (dd[8:10], dd[5:7], dd[0:4])
        checked += 1
        ev = _af("/fixtures/events", {"fixture": fid}).get("response", [])
        goals = []
        for e in ev:
            if e.get("type") != "Goal":
                continue
            t = e.get("time") or {}
            goals.append(((t.get("elapsed") or 0), (t.get("extra") or 0), (e.get("team") or {}).get("id")))
        goals.sort(key=lambda x: x[0] + x[1])
        if not goals or (goals[0][0] + goals[0][1]) > 16:
            continue
        sc = (f.get("score") or {}).get("halftime") or {}
        hh, ha = sc.get("home") or 0, sc.get("away") or 0
        st_h, st_a = fth - hh, fta - ha
        time_str = dd[11:16] if len(dd) >= 16 else ""

        def _mm(m, x):
            return (str(m) + "+" + str(x)) if x else str(m)
        gcell = ", ".join(('<span class="away-goal">' + _mm(m, x) + "'</span>") if t != htid else (_mm(m, x) + "'")
                          for m, x, t in goals)
        lname = league_label or str(lid)
        row = ("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
               "<td>%d-%d</td><td>%d-%d</td><td>%d-%d</td><td>%s</td><td>-</td><td>-</td><td>-</td></tr>") % (
               season, date_disp, time_str, home, away, lname, hh, ha, st_h, st_a, fth, fta, gcell)
        rows.append({"fixture_id": fid, "date": date_disp, "home": home, "away": away, "row": row})
        time.sleep(0.25)  # ritmo piu' prudente per non sbattere sul rate limit api-sports
    return jsonify({"league_id": lid, "league_name": league_label, "season": season,
                    "checked": checked, "count": len(rows), "rows": rows})

@app.route("/api/admin/delete-fixture", methods=["DELETE"])
def admin_delete_fixture():
    expected_token = os.environ.get("INGEST_TOKEN", "")
    received_token = request.headers.get("X-Ingest-Token", "")
    if not expected_token or not hmac.compare_digest(received_token, expected_token):
        return jsonify({"error": "unauthorized"}), 401
    fixture_id = request.args.get("fixture_id", type=int)
    if fixture_id is None:
        return jsonify({"error": "missing fixture_id"}), 400
    execute("DELETE FROM matches WHERE fixture_id=?", (fixture_id,))
    return jsonify({"ok": True, "deleted_fixture_id": fixture_id})


@app.route('/download/league/<path:league_ref>')
def download_league(league_ref):
    """Genera e scarica un file HTML con tutte le partite early-goal di una lega."""
    from flask import Response
    from datetime import datetime

    # Accetta sia ID numerico che nome lega
    try:
        lid = int(league_ref)
        info = query("SELECT id, name FROM leagues WHERE id=?", (lid,))
    except ValueError:
        info = query("SELECT id, name FROM leagues WHERE name=?", (league_ref,))
        if info:
            lid = info[0]['id']
    if not info:
        return jsonify({'error': 'League not found'}), 404
    league_name = info[0]['name']

    matches = query("""
        SELECT season, date_str, sort_date, time_str,
               home_team, away_team,
               ht_home, ht_away, st_home, st_away, ft_home, ft_away,
               goals_html, first_goal_min
        FROM matches
        WHERE league_id=?
        ORDER BY season DESC, sort_date ASC, time_str ASC
    """, (lid,))

    css = (
        'body{font-family:Arial,sans-serif;margin:24px;background:#f5f7fb;color:#172033}'
        'table{width:100%;border-collapse:collapse;background:#fff}'
        'th,td{border:1px solid #d9e0ee;padding:8px 10px;text-align:left;vertical-align:top;font-size:13px}'
        'th{background:#1f3b73;color:#fff}'
        '.away-goal{color:#d11a2a;font-weight:700}'
        'tr:nth-child(even) td{background:#f8faff}'
    )

    now = datetime.now().strftime('%d/%m/%Y, %H:%M:%S')
    count = len(matches)

    rows = []
    for m in matches:
        parts = (m['date_str'] or '').split('-')
        date_it = f"{parts[2]}/{parts[1]}/{parts[0]}" if len(parts) == 3 else (m['date_str'] or '')
        ht = f"{m['ht_home']}-{m['ht_away']}"
        st = f"{m['st_home']}-{m['st_away']}"
        ft = f"{m['ft_home']}-{m['ft_away']}"
        rows.append(
            f"<tr><td>{m['season']}</td><td>{date_it}</td><td>{m['time_str'] or ''}</td>"
            f"<td>{m['home_team']}</td><td>{m['away_team']}</td><td>{league_name}</td>"
            f"<td>{ht}</td><td>{st}</td><td>{ft}</td>"
            f"<td>{m['goals_html'] or ''}</td><td>-</td><td>-</td><td>-</td></tr>"
        )

    if not rows:
        rows.append("<tr><td colspan='13'>Nessuna partita trovata con primo gol entro il 16'.</td></tr>")

    html = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<title>{league_name} - Primo gol entro 16 minuti</title>
<style>{css}</style>
</head>
<body>
<h1>{league_name} - Primo gol entro il 16 minuto</h1>
<p>Generato il {now} | Partite trovate: {count}</p>
<table>
<thead>
<tr><th>Stagione</th><th>Data</th><th>Ora</th><th>Casa</th><th>Ospite</th><th>Campionato</th>
<th>1T</th><th>2T</th><th>Finale</th><th>Minuti gol</th><th>Quota 1</th><th>Quota X</th><th>Quota 2</th></tr>
</thead>
<tbody>
{"".join(rows)}
</tbody>
</table>
</body>
</html>"""

    filename = f'{lid}_gol-16min.html'
    return Response(
        html,
        mimetype='text/html',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'}
    )

if __name__ == '__main__':
    # Auto-migrazione se il DB ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ¨ assente o vuoto
    if not DB_PATH.exists() or not tables_exist():
        print("=" * 55)
        print("  Database non trovato o vuoto.")
        print("  Avvio migrazione automatica dai file HTML...")
        print("=" * 55)
        try:
            import migrate
            migrate.DB_PATH = DB_PATH
            migrate.DATA_DIR = DB_PATH.parent / 'data'  # data/ nel repo
            migrate.run()
        except Exception as e:
            print(f"ERRORE migrazione: {e}")
            print("Assicurati che i file *_gol-16min.html")
            print(f"siano nella cartella: {DB_PATH.parent / 'data'}")
            raise SystemExit(1)

    print("=" * 55)
    print("  Football Stats Live App")
    print("=" * 55)
    leagues = query("SELECT COUNT(*) AS n FROM leagues")[0]['n']
    matches = query("SELECT COUNT(*) AS n FROM matches")[0]['n']
    print(f"  Campionati: {leagues} | Partite: {matches:,}")
    print("  Live early-goal: pipeline a tick (/api/live-earlygoal-tick, APISPORTS_KEY)")
    print(f"  ÃÂÃÂÃÂÃÂ¢ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂº http://localhost:{PORT}")
    print("=" * 55)

    app.run(host='0.0.0.0', port=PORT, debug=False, use_reloader=False)
