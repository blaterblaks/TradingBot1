# bot_server.py (Version pour Déploiement en Ligne)
from fastapi import FastAPI, HTTPException
from threading import Thread
import time
import pandas as pd
import numpy as np
import os
from alpaca_trade_api.rest import REST, TimeFrame 
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import json

# =============================
# CONFIGURATION ALPACA (SÉCURISÉE)
# =============================
# Le code va maintenant lire les clés depuis les "variables d'environnement" du serveur.
# C'est une méthode sécurisée qui évite de mettre vos clés dans le code.
API_KEY = os.getenv("API_KEY")
API_SECRET = os.getenv("API_SECRET")

# On vérifie que les clés ont bien été trouvées sur le serveur.
if not API_KEY or not API_SECRET:
    raise ValueError("ERREUR: Les variables d'environnement API_KEY et API_SECRET doivent être définies sur le serveur Render.")

api = REST(API_KEY, API_SECRET, base_url="https://paper-api.alpaca.markets")

# (Le reste du code est identique, aucune autre modification n'est nécessaire)

# =============================
# ETAT DU BOT
# =============================
bot_active = False
demo_mode = True
ai_mode = False
open_trades = {}

# =============================
# SERVEUR FASTAPI
# =============================
app = FastAPI()

@app.get("/history")
def get_history():
    history_file = "bot_history.csv"
    if not os.path.exists(history_file):
        return []
    try:
        df = pd.read_csv(history_file)
        return json.loads(df.to_json(orient="records"))
    except Exception as e:
        print(f"Erreur lors de la lecture de l'historique: {e}")
        raise HTTPException(status_code=500, detail="Erreur interne du serveur")

@app.get("/account")
def get_account_info():
    try:
        account = api.get_account()
        positions = api.list_positions()
        position_symbols = [p.symbol for p in positions]
        return {"cash": f"{float(account.cash):.2f}$", "positions": position_symbols}
    except Exception as e:
        print(f"Erreur lors de la récupération des données du compte: {e}")
        return {"cash": "Erreur", "positions": []}

@app.post("/start")
def start_bot(): global bot_active; bot_active = True; return {"message": "Bot activé"}
@app.post("/stop")
def stop_bot(): global bot_active; bot_active = False; return {"message": "Bot arrêté"}
@app.post("/demo")
def set_demo(): global demo_mode; demo_mode = True; return {"message": "Mode démo activé"}
@app.post("/real")
def set_real(): global demo_mode; demo_mode = False; return {"message": "Mode réel activé ! Attention aux fonds."}
@app.post("/ai")
def set_ai(): global ai_mode; ai_mode = True; return {"message": "Mode IA activé"}

# =============================
# HISTORIQUE ET APPRENTISSAGE (ML)
# =============================
history_file = "bot_history.csv"
scaler = StandardScaler()
ml_model = LogisticRegression()

def save_trade_result(df_entry, action, result):
    df_to_save = df_entry.copy()
    df_to_save['action'] = action
    df_to_save['result'] = result
    header = not os.path.exists(history_file)
    df_to_save.to_csv(history_file, mode='a', header=header, index=False)

def train_model():
    if not os.path.exists(history_file): return
    df = pd.read_csv(history_file)
    df_finished = df[df['result'].notna()].copy()
    if len(df_finished) < 10: return
    print(f"Entraînement du modèle sur {len(df_finished)} exemples...")
    features = ['close', 'SMA20', 'SMA50', 'EMA20', 'RSI', 'MACD', 'MACD_signal', 'BB_upper', 'BB_lower']
    df_finished['target'] = df_finished['result'].apply(lambda x: 1 if x == 'WIN' else 0)
    X = df_finished[features].fillna(0)
    y = df_finished['target']
    X_scaled = scaler.fit_transform(X)
    ml_model.fit(X_scaled, y)
    print("Modèle entraîné !")

def predict_action(df):
    try:
        features = ['close', 'SMA20', 'SMA50', 'EMA20', 'RSI', 'MACD', 'MACD_signal', 'BB_upper', 'BB_lower']
        X = df[features].iloc[-1:].fillna(0)
        X_scaled = scaler.transform(X)
        proba_win = ml_model.predict_proba(X_scaled)[0][1] 
        print(f"Probabilité de gain estimée : {proba_win:.2f}")
        if proba_win > 0.7: return "BUY"
        else: return "HOLD"
    except Exception as e:
        print(f"Erreur de prédiction, fallback sur la stratégie simple: {e}")
        return ai_decision(df)

# =============================
# LOGIQUE DE TRADING
# =============================
def get_market_data(symbol="EURUSD", limit=100):
    barset = api.get_barset(symbol, 'minute', limit=limit)
    data = barset[symbol]
    df = pd.DataFrame([{'time': bar.t, 'open': bar.o, 'high': bar.h, 'low': bar.l, 'close': bar.c, 'volume': bar.v} for bar in data])
    df['time'] = pd.to_datetime(df['time'])
    return df

def compute_indicators(df):
    df['SMA20'] = df['close'].rolling(20).mean()
    df['SMA50'] = df['close'].rolling(50).mean()
    df['EMA20'] = df['close'].ewm(span=20, adjust=False).mean()
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -1*delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['BB_upper'] = df['SMA20'] + 2*df['close'].rolling(20).std()
    df['BB_lower'] = df['SMA20'] - 2*df['close'].rolling(20).std()
    return df

def ai_decision(df):
    last = df.iloc[-1]
    signals = sum([
        1 if last['SMA20'] > last['SMA50'] else -1,
        1 if last['close'] > last['EMA20'] else -1,
        -1 if last['RSI'] > 70 else (1 if last['RSI'] < 30 else 0),
        1 if last['MACD'] > last['MACD_signal'] else -1,
        -1 if last['close'] > last['BB_upper'] else (1 if last['close'] < last['BB_lower'] else 0)
    ])
    if signals > 1: return "BUY"
    elif signals < -1: return "SELL"
    return "HOLD"

def check_and_close_trades(current_df):
    current_price = current_df.iloc[-1]['close']
    current_time = current_df.iloc[-1]['time']
    trades_to_close = []
    for trade_id, trade_data in open_trades.items():
        if current_time >= trade_data['entry_time'] + timedelta(minutes=15):
            profit = current_price - trade_data['entry_price']
            result = 'WIN' if profit > 0 else 'LOSS'
            print(f"Clôture du trade {trade_id}: Entrée à {trade_data['entry_price']:.2f}, Sortie à {current_price:.2f}, Résultat: {result}")
            save_trade_result(trade_data['df_entry'], trade_data['action'], result)
            if not demo_mode:
                try: api.submit_order(symbol="EURUSD", qty=10000, side='sell', type='market', time_in_force='gtc')
                except Exception as e: print(f"Erreur lors de la clôture de la position {trade_id}: {e}")
            trades_to_close.append(trade_id)
    for trade_id in trades_to_close:
        del open_trades[trade_id]

# =============================
# BOUCLE PRINCIPALE DU BOT
# =============================
def bot_loop():
    while True:
        if bot_active:
            try:
                print(f"--- BOT ACTIF ({datetime.now()}) ---")
                print(f"Demo: {demo_mode}, IA: {ai_mode}, Trades ouverts: {len(open_trades)}")
                
                df = get_market_data("EURUSD")
                df = compute_indicators(df)
                
                check_and_close_trades(df)

                if ai_mode:
                    train_model()

                if len(open_trades) == 0:
                    action = predict_action(df) if ai_mode else ai_decision(df)
                    print(f"Action décidée : {action}")

                    if action == "BUY":
                        entry_price = df.iloc[-1]['close']
                        trade_id = f"trade_{int(time.time())}"
                        open_trades[trade_id] = {
                            'entry_price': entry_price,
                            'entry_time': df.iloc[-1]['time'],
                            'action': 'BUY',
                            'df_entry': df.iloc[-1:]
                        }
                        print(f"Ouverture du trade {trade_id} à {entry_price:.2f}")

                        if not demo_mode:
                            api.submit_order(symbol="EURUSD", qty=10000, side="buy", type="market", time_in_force="gtc")
                            print("ORDRE RÉEL ENVOYÉ !")

            except Exception as e:
                print(f"ERREUR MAJEURE DANS LA BOUCLE DU BOT: {e}")

        time.sleep(60)

Thread(target=bot_loop, daemon=True).start()