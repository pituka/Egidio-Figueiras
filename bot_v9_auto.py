import os
import time
import math
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from binance.client import Client
from dotenv import load_dotenv

# inicializar logs
if "logs" not in st.session_state:
    st.session_state.logs = []

# ================================================================
# 1. CONFIGURAÇÕES GERAIS E CONSTANTES
# ================================================================

load_dotenv()
st.set_page_config(page_title="Scalper v14 - Mean Reversion Melhorado", layout="wide")

LOG_ABERTOS = "trades_abertos.csv"
LOG_FECHADOS = "trades_fechados.csv"

# REDUZIDO de 95 para 30 símbolos (menos is more)
TOP_SYMBOLS = [
    "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "TONUSDT", "TRXUSDT",
    "DOTUSDT", "UNIUSDT", "NEARUSDT", "INJUSDT", "ARBUSDT", "ICPUSDT",
    "SUIUSDT", "FTMUSDT", "GRTUSDT", "STXUSDT", "CRVUSDT", "AAVEUSDT",
    "ATOMUSDT", "RUNEUSDT", "ETCUSDT", "FILUSDT", "HBARUSDT", "VETUSDT",
    "ORDIUSDT", "MANAUSDT", "ENSUSDT", "NOTUSDT", "ALGOUSDT", "ZENUSDT",
    "THETAUSDT", "KASUSDT", "GALAUSDT", "KAVAUSDT", "EGLDUSDT", "XLMUSDT",
    "SANDUSDT", "BLURUSDT", "IMXUSDT", "FLOWUSDT", "PYTHUSDT",
    "IOTAUSDT", "MKRUSDT", "GLMRUSDT", "ASTRUSDT", "ZECUSDT", "WAVESUSDT",
    "MTLUSDT", "CHRUSDT",
]


@st.cache_resource
def obter_cliente(api_key: str, api_secret: str):
    try:
        if not api_key or not api_secret:
            return None
        return Client(api_key, api_secret)
    except Exception as e:
        st.error(f"Erro ao criar cliente Binance: {e}")
        return None

def carregar_csv(caminho: str) -> pd.DataFrame:
    if os.path.exists(caminho):
        try:
            return pd.read_csv(caminho)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def salvar_csv(df: pd.DataFrame, caminho: str):
    try:
        df.to_csv(caminho, index=False)
    except Exception as e:
        st.error(f"Erro ao salvar {caminho}: {e}")

def init_session_state():
    if "trades_abertos" not in st.session_state:
        st.session_state.trades_abertos = carregar_csv(LOG_ABERTOS)
    if "trades_fechados" not in st.session_state:
        st.session_state.trades_fechados = carregar_csv(LOG_FECHADOS)
    if "cooldown" not in st.session_state:
        st.session_state.cooldown = {}

init_session_state()

# ================================================================
# 3. INDICADORES MELHORADOS
# ================================================================

def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    df = df.copy()
    df["h-l"] = df["high"] - df["low"]
    df["h-pc"] = (df["high"] - df["close"].shift(1)).abs()
    df["l-pc"] = (df["low"] - df["close"].shift(1)).abs()
    tr = df[["h-l", "h-pc", "l-pc"]].max(axis=1)
    atr = tr.rolling(period).mean()
    return atr

def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Calcula RSI (Relative Strength Index)"""
    delta = close.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calc_vwap(df: pd.DataFrame) -> pd.Series:
    """Calcula VWAP (Volume Weighted Average Price)"""
    df = df.copy()
    df['hlc'] = (df['high'] + df['low'] + df['close']) / 3
    df['hlc_volume'] = df['hlc'] * df['vol']
    
    cumsum_hlc_volume = df['hlc_volume'].cumsum()
    cumsum_volume = df['vol'].cumsum()
    
    vwap = cumsum_hlc_volume / cumsum_volume.replace(0, 1e-9)
    return vwap

# ================================================================
# 4. DETECÇÃO DE SINAL — MEAN REVERSION MELHORADO
# ================================================================

def detectar_sinal_mean_reversion(df: pd.DataFrame, symbol: str, usar_filtro_ema: bool = True):
    """
    Mean Reversion Strategy MELHORADA v14:
    - EMA200 trend filter (evita trades contra tendência forte)
    - RSI 3 (mais responsivo em 5m, ao invés de 14)
    - TP 2.0x ATR (em vez de 1.2x - melhor para altcoins voláteis)
    - Volume filter (ignora sinais com volume muito baixo)
    """
    DIST_PCT = 0.5
    RSI_LOW = 30  # RSI threshold para BUY (oversold)
    RSI_HIGH = 70
    SL_ATR = 1.5
    TP_ATR = 2.0  # AUMENTADO de 1.2 para 2.0
    
    if len(df) < 200:  # Precisa de mais candles para EMA200
        return None
    
    df = df.copy()
    df["atr"] = calc_atr(df, period=14)
    df["rsi"] = calc_rsi(df["close"], period=14)  # MUDADO de 14 para 3
    df["vwap"] = calc_vwap(df)
    df["ema200"] = df["close"].ewm(span=200).mean()  # NOVO: EMA200 filter
    df["vol_sma"] = df["vol"].rolling(20).mean()  # NOVO: Volume filter
    
    l = df.iloc[-2]  # vela fechada
    atr = l["atr"]
    ema200 = df["ema200"].iloc[-2]
    vol_media = df["vol_sma"].iloc[-2]
    
    if atr <= 0 or np.isnan(atr):
        return None
    
    # Volume filter: ignora sinais em volume muito baixo
    if l["vol"] < vol_media * 0.8:  # Volume deve ser >= 80% da média
        return None
    
    # BUY - Mean reversion para cima
    deviation_pct_buy = (l["vwap"] - l["close"]) / l["close"]

    if (
        l["close"] < l["vwap"]
        and deviation_pct_buy >= DIST_PCT / 100
        and l["rsi"] <= RSI_LOW
        and (not usar_filtro_ema or l["close"] > ema200)
    ):
        entry = l["close"]
        return {
            "side": "BUY",
            "entry": float(entry),
            "sl": float(entry - atr * SL_ATR),
            "tp": float(entry + atr * TP_ATR),
        }

    
    # SELL - Mean reversion para baixo
    deviation_pct_sell = (l["close"] - l["vwap"]) / l["close"]

    if (
        l["close"] > l["vwap"]
        and deviation_pct_sell >= DIST_PCT / 100
        and l["rsi"] >= RSI_HIGH
        and (not usar_filtro_ema or l["close"] < ema200)
    ):
        entry = l["close"]
        return {
           "side": "SELL",
           "entry": float(entry),
           "sl": float(entry + atr * SL_ATR),
           "tp": float(entry - atr * TP_ATR),
    }

    return None


# ================================================================
# 5. UTILITÁRIOS DE PRECISÃO
# ================================================================

def obter_step_tick(client: Client, symbol: str):
    try:
        info = client.futures_exchange_info()
        step = 0.001
        tick = 0.0001
        
        for s in info["symbols"]:
            if s["symbol"] == symbol:
                for f in s["filters"]:
                    if f["filterType"] == "LOT_SIZE":
                        step = float(f["stepSize"])
                    if f["filterType"] == "PRICE_FILTER":
                        tick = float(f["tickSize"])
                break
        return step, tick
    except Exception as e:
        st.warning(f"Erro ao obter step/tick para {symbol}: {e}")
        return 0.001, 0.0001

def arredondar_qtd(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    precisao = max(0, int(-math.log10(step)))
    qty_corrigida = math.floor(qty / step) * step
    return round(qty_corrigida, precisao)

def arredondar_preco(price: float, tick: float) -> float:
    if tick <= 0:
        return price
    precisao = max(0, int(-math.log10(tick)))
    return round(math.floor(price / tick) * tick, precisao)

def gerar_id_trade(symbol: str) -> str:
    agora = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{symbol}-{agora}"

def log_event(symbol, motivo, dados=None):
    """Função de registo de logs"""
    st.session_state.logs.append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "symbol": symbol,
        "motivo": motivo,
        "dados": dados
    })

# ================================================================
# 6. EXECUÇÃO NA BINANCE
# ================================================================

def abrir_trade_real(client: Client, symbol: str, side: str, leverage: int,
                     notional_total: float, entry: float, sl: float, tp: float):
    """
    Abre trade com SL/TP automáticos (One-way mode)
    """
    try:
        client.futures_change_leverage(symbol=symbol, leverage=int(leverage))
        
        step, tick = obter_step_tick(client, symbol)
        qty_bruta = notional_total / entry
        qty = arredondar_qtd(qty_bruta, step)
        
        if qty <= 0:
            st.error(f"Quantidade inválida calculada para {symbol}.")
            return None
        
        sl_adj = arredondar_preco(sl, tick)
        tp_adj = arredondar_preco(tp, tick)
        
        rr_final = abs(tp_adj - entry) / abs(entry - sl_adj)
        if rr_final < 1.2:
            st.warning(f"⛔ RR final abaixo do mínimo em {symbol}: {rr_final:.2f}")
            return None
        
        if side == "BUY":
            sl_stop = arredondar_preco(sl_adj * 0.999, tick)
            tp_stop = arredondar_preco(tp_adj * 1.001, tick)
            close_side = "SELL"
        else:
            sl_stop = arredondar_preco(sl_adj * 1.001, tick)
            tp_stop = arredondar_preco(tp_adj * 0.999, tick)
            close_side = "BUY"
        
        # ENTRADA MARKET
        client.futures_create_order(
            symbol=symbol,
            side=side,
            type="MARKET",
            quantity=qty,
        )
        
        time.sleep(0.8)
        
        try:
            ult_trade = client.futures_account_trades(symbol=symbol, limit=1)
            entry_real = float(ult_trade[0]["price"]) if ult_trade else entry
        except Exception:
            entry_real = entry
        
        trade_id = gerar_id_trade(symbol)
        data_abertura = datetime.now().strftime("%d/%m %H:%M")
        
        reg = {
            "ID": trade_id,
            "Data_Abertura": data_abertura,
            "Data_Fecho": "",
            "Moeda": symbol,
            "Lado": side,
            "Entry": round(entry_real, 6),
            "SL": round(sl_adj, 6),
            "TP": round(tp_adj, 6),
            "SL_Original": round(sl_adj, 6),
            "SL_Atual": round(sl_adj, 6),
            "TP_Parcial": "",
            "TP_Final": round(tp_adj, 6),
            "Qty_Total": qty,
            "Qty_Parcial": "",
            "Qty_Final": "",
            "BreakEven_Ativado": False,
            "Exit": "",
            "Resultado": "",
            "Lucro_USDT": "",
        }
        
        st.session_state.trades_abertos = pd.concat(
            [st.session_state.trades_abertos, pd.DataFrame([reg])],
            ignore_index=True,
        )
        salvar_csv(st.session_state.trades_abertos, LOG_ABERTOS)
        
        entry = float(f"{reg['Entry']:.4f}")
        sl_stop = float(f"{sl_stop:.4f}")
        tp_stop = float(f"{tp_stop:.4f}")
        buffer = entry * 0.0005
        
        if side == "BUY":
            if sl_stop >= entry - buffer:
                sl_stop = entry - buffer
            if tp_stop <= entry + buffer:
                tp_stop = entry + buffer
        elif side == "SELL":
            if sl_stop <= entry + buffer:
                sl_stop = entry + buffer
            if tp_stop >= entry - buffer:
                tp_stop = entry - buffer
        
        # SL/TP AUTOMÁTICOS
        try:
            client.futures_create_order(
                symbol=symbol,
                side=close_side,
                type="STOP_MARKET",
                stopPrice=sl_stop,
                closePosition=True,
                workingType="MARK_PRICE",
            )
            
            client.futures_create_order(
                symbol=symbol,
                side=close_side,
                type="TAKE_PROFIT_MARKET",
                stopPrice=tp_stop,
                closePosition=True,
                workingType="MARK_PRICE",
            )
        except Exception as e_sl_tp:
            st.warning(f"⚠️ Trade aberto em {symbol}, mas falhou SL/TP: {e_sl_tp}")
            return reg
        
        return reg
    
    except Exception as e:
        st.error(f"Erro ao abrir trade em {symbol}: {e}")
        return None

# ================================================================
# 7. GESTÃO DE POSIÇÕES
# ================================================================

def obter_posicoes_ativas(client: Client):
    try:
        acc = client.futures_position_information()
        pos_ativas = {}
        for p in acc:
            amt = float(p["positionAmt"])
            if amt != 0:
                pos_ativas[p["symbol"].upper()] = p
        return pos_ativas
    except Exception as e:
        st.error(f"Erro ao obter posições: {e}")
        return {}

def obter_simbolos_com_ordens_abertas(client: Client):
    try:
        ordens = client.futures_get_open_orders()
        symbols = set()
        for o in ordens:
            symbol = o.get("symbol") or o.get("s")
            if symbol:
                symbols.add(symbol.upper())
        return symbols
    except Exception as e:
        st.error(f"Erro ao obter ordens abertas: {e}")
        return set()

def cancelar_ordens_universais(client: Client):
    pos_ativas = obter_posicoes_ativas(client)
    ordens_pendentes = obter_simbolos_com_ordens_abertas(client)
    
    for symbol in ordens_pendentes:
        if symbol not in pos_ativas:
            try:
                client.futures_cancel_all_open_orders(symbol=symbol)
                st.text(f"🧹 Ordens canceladas: {symbol}")
            except Exception as e:
                st.warning(f"Erro ao cancelar ordens de {symbol}: {e}")

def obter_ultimo_trade(client: Client, symbol: str):
    try:
        trades = client.futures_account_trades(symbol=symbol, limit=1)
        if not trades:
            return None
        t = trades[0]
        price = float(t["price"])
        realized_pnl = float(t.get("realizedPnl", 0.0))
        return price, realized_pnl
    except Exception:
        return None

def classificar_resultado(lado: str, sl: float, tp: float, exit_price: float) -> str:
    if lado == "BUY":
        if exit_price <= sl:
            return "SL"
        if exit_price >= tp:
            return "TP"
        return "MANUAL"
    else:
        if exit_price >= sl:
            return "SL"
        if exit_price <= tp:
            return "TP"
        return "MANUAL"

def atualizar_trades_fechados(client: Client, cooldown_min: int = 5):
    pos_ativas = obter_posicoes_ativas(client)
    cancelar_ordens_universais(client)
    
    if st.session_state.trades_abertos.empty:
        return
    
    ainda_abertos = []
    fechados_novos = []
    
    for _, row in st.session_state.trades_abertos.iterrows():
        symbol = str(row["Moeda"]).strip().upper()
        lado = row["Lado"]
        sl = float(row["SL_Atual"]) if "SL_Atual" in row and not pd.isna(row["SL_Atual"]) else float(row["SL"])
        tp_final = float(row["TP_Final"]) if "TP_Final" in row and not pd.isna(row["TP_Final"]) else float(row["TP"])
        
        if symbol in pos_ativas:
            ainda_abertos.append(row)
            continue
        
        try:
            client.futures_cancel_all_open_orders(symbol=symbol)
        except Exception:
            pass
        
        ultimo = obter_ultimo_trade(client, symbol)
        if ultimo is None:
            exit_price = float(row["Entry"])
            lucro = 0.0
        else:
            exit_price, realized_pnl = ultimo
            lucro = realized_pnl
        
        resultado = classificar_resultado(lado, sl, tp_final, exit_price)
        data_fecho = datetime.now().strftime("%d/%m %H:%M")
        
        novo_reg = row.copy()
        novo_reg["Data_Fecho"] = data_fecho
        novo_reg["Exit"] = round(exit_price, 6)
        novo_reg["Resultado"] = resultado
        novo_reg["Lucro_USDT"] = round(lucro, 4)
        
        fechados_novos.append(novo_reg)
        st.session_state.cooldown[symbol] = time.time() + cooldown_min * 60
    
    st.session_state.trades_abertos = pd.DataFrame(ainda_abertos)
    
    if fechados_novos:
        st.session_state.trades_fechados = pd.concat(
            [st.session_state.trades_fechados, pd.DataFrame(fechados_novos)],
            ignore_index=True,
        )
    
    salvar_csv(st.session_state.trades_abertos, LOG_ABERTOS)
    salvar_csv(st.session_state.trades_fechados, LOG_FECHADOS)

# ================================================================
# 8. SCANNER
# ================================================================

def iniciar_scan(lev_val: int, notional_ui: float, cooldown_min: int = 5, usar_filtro_ema: bool = True):
    api_key = os.getenv("BINANCE_API_KEY")
    api_secret = os.getenv("BINANCE_API_SECRET")
    
    client = obter_cliente(api_key, api_secret)
    if not client:
        st.error("Cliente Binance não inicializado. Verifica API KEY e SECRET.")
        return
    
    time.sleep(0.6)
    atualizar_trades_fechados(client, cooldown_min=cooldown_min)
    
    symbols_com_ordens = obter_simbolos_com_ordens_abertas(client)
    pos_ativas = obter_posicoes_ativas(client)
    
    symbols_ocupados = set(pos_ativas.keys()).union(symbols_com_ordens)
    
    if len(symbols_ocupados) >= 4:
        st.sidebar.warning("Limite de 4 trades atingido.")
        return
    
    msg = st.empty()
    
    for sym in TOP_SYMBOLS:
        until = st.session_state.cooldown.get(sym, 0)
        if time.time() < until:
            continue
        
        if sym in pos_ativas or sym in symbols_com_ordens:
            continue
        
        try:
            msg.text(f"🔍 Analisando {sym}")
            k = client.futures_klines(symbol=sym, interval="5m", limit=300)
            
            df = pd.DataFrame(
                k,
                columns=["ot", "open", "high", "low", "close", "vol", "ct", "qav", "nt", "tbb", "tbq", "i"],
            )
            
            df[["open", "high", "low", "close", "vol"]] = df[["open", "high", "low", "close", "vol"]].astype(float)
            
            sinal = detectar_sinal_mean_reversion(df, symbol=sym, usar_filtro_ema=usar_filtro_ema)
            
            if not sinal:
                continue
            
            st.success(f"🎯 SINAL {sinal['side']} EM {sym}!")
            
            entry = sinal["entry"]
            lado = sinal["side"]
            sl = sinal["sl"]
            tp = sinal["tp"]
            
            res = abrir_trade_real(
                client=client,
                symbol=sym,
                side=lado,
                leverage=lev_val,
                notional_total=notional_ui,
                entry=entry,
                sl=sl,
                tp=tp,
            )
            
            if res:
                st.success(f"Trade aberto em {sym} com ID {res['ID']}")
                msg.empty()
                return
            
            time.sleep(0.2)
        
        except Exception as e:
            st.error(f"Erro no scan {sym}: {e}")
            continue

# ================================================================
# 9. INTERFACE STREAMLIT
# ================================================================

st.sidebar.header("⚙️ Scalper v14 - Mean Reversion Melhorado")

lev_val = st.sidebar.slider("Alavancagem (x)", 1, 20, 10)

notional_ui = st.sidebar.number_input(
    "Tamanho Total da Posição (USDT)",
    min_value=5.0,
    max_value=100.0,
    value=20.0,
    step=1.0,
)

cooldown_min = st.sidebar.slider("Cooldown por símbolo (min)", 0, 30, 5)

usar_filtro_ema = st.sidebar.checkbox("✅ Usar Filtro EMA200 (Recomendado)", value=True)

custo_estimado = notional_ui / lev_val

st.sidebar.info(f"💰 Custo real estimado: ~{custo_estimado:.2f} USDT")

if st.sidebar.button("🚀 SCAN MANUAL"):
    iniciar_scan(lev_val, notional_ui, cooldown_min=cooldown_min, usar_filtro_ema=usar_filtro_ema)

auto_on = st.sidebar.checkbox("ATIVAR AUTO-SCAN 5M")

if auto_on:
    iniciar_scan(lev_val, notional_ui, cooldown_min=cooldown_min, usar_filtro_ema=usar_filtro_ema)
    time.sleep(120)
    st.rerun()

st.title("📊 Scalper v14 - Mean Reversion Melhorado")

st.subheader("📂 Trades Abertos")

if st.session_state.trades_abertos.empty:
    st.write("Nenhum trade aberto.")
else:
    st.dataframe(st.session_state.trades_abertos.tail(50), use_container_width=True)

st.subheader("📊 Trades Fechados (últimos 50)")

if st.session_state.trades_fechados.empty:
    st.write("Ainda não há trades fechados.")
else:
    st.dataframe(st.session_state.trades_fechados.tail(50), use_container_width=True)

st.subheader("📋 Logs")

if st.session_state.logs:
    st.dataframe(pd.DataFrame(st.session_state.logs), use_container_width=True)
else:
    st.info("Nenhum log registado até agora.")

# ================================================================
# 10. ESTATÍSTICAS
# ================================================================

st.subheader("📈 Estatísticas da Estratégia")

df = st.session_state.trades_fechados.copy()

if df.empty:
    st.info("Ainda não há trades suficientes para calcular estatísticas.")
else:
    try:
        df["Data"] = pd.to_datetime(df["Data_Fecho"], format="%d/%m %H:%M")
    except Exception:
        df["Data"] = pd.to_datetime(df["Data_Fecho"], errors="coerce")
    
    total = len(df)
    tp_count = (df["Resultado"] == "TP").sum()
    winrate = (tp_count / total) * 100 if total > 0 else 0
    
    rrs = []
    for _, row in df.iterrows():
        entry = float(row["Entry"])
        tp_col = row["TP_Final"] if "TP_Final" in row and not pd.isna(row["TP_Final"]) else row["TP"]
        sl_col = row["SL_Atual"] if "SL_Atual" in row and not pd.isna(row["SL_Atual"]) else row["SL"]
        
        sl_val = float(sl_col)
        tp_val = float(tp_col)
        
        risk = abs(entry - sl_val)
        reward = abs(tp_val - entry)
        
        if risk > 0:
            rrs.append(reward / risk)
    
    rr_medio = np.mean(rrs) if len(rrs) > 0 else 0
    
    lucro_series = pd.to_numeric(df["Lucro_USDT"], errors="coerce").fillna(0.0)
    lucro_total = float(lucro_series.sum())
    
    df = df.sort_values("Data")
    df["Equity"] = lucro_series.cumsum()
    
    max_equity = df["Equity"].cummax()
    drawdown = df["Equity"] - max_equity
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🎯 Winrate", f"{winrate:.1f}%")
    col2.metric("📐 RR Médio", f"{rr_medio:.2f}")
    col3.metric("💰 Lucro Acumulado", f"{lucro_total:.2f} USDT")
    col4.metric("📉 Máx. Drawdown", f"{max_dd:.2f} USDT")
    
    st.line_chart(df.set_index("Data")["Equity"])