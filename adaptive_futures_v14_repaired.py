"""Adaptive Futures v14, repaired offline review copy.

This module calculates paper-trading decisions and returns local action records.
It does not transmit orders or contact a broker. The required snapshot field
active_contracts maps each instrument symbol to its independently verified
active contract, separate from the per-contract quantity limits. Unverified
rows cannot drive an entry. See cycle_from_json for recovery output.
"""
from __future__ import annotations
import hashlib, json, math, statistics
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

GOAL = 1500.0
MAX_TRADES = 3
MIN_POSITION_VALUE = 4000.0
STOP_TICKS = 2
TARGET_TICKS = (4, 5, 6)
BRACKET_RATIOS = {4: "2:1", 5: "2.5:1", 6: "3:1"}
BRACKET_LOOKBACK = 60
PATH_INTERVALS = 3
FAVORABLE_QUANTILE = 0.75
ADVERSE_QUANTILE = 0.80
BRACKET_HISTORY_SECONDS = 300
DEMO_ACCOUNT = 'PAPER-ACCOUNT-PLACEHOLDER'
# tick size, USD/tick, USD/point
MARKETS = {'MNQ': (0.25, 0.50, 2.0), 'MES': (0.25, 1.25, 5.0), 'MYM': (1.0, 0.50, 0.50), 'ES': (0.25, 12.50, 50.0)}
PRIORITY = ('MNQ', 'MES', 'MYM', 'ES')
TZ = ZoneInfo('America/Chicago')
STATE = Path('adaptive_futures_v14_repaired_state.json')

def number(x):
    try:
        n = float(x)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError): return None

def timestamp(x):
    t = datetime.fromisoformat(str(x).replace('Z', '+00:00'))
    if t.tzinfo is None: raise ValueError('Timezone required')
    return t.astimezone(timezone.utc)

def uid(*values):
    return hashlib.sha256('|'.join(map(str, values)).encode()).hexdigest()[:24]

def clamp(x): return max(-1.0, min(1.0, x))

def rounded_tick(price, tick): return round(price / tick) * tick


def weighted_quantile(values, quantile):
    """Return an empirical quantile from (value, positive similarity weight)."""
    ordered=sorted(values)
    cutoff=quantile*sum(w for _,w in ordered)
    cumulative=0.0
    for value,weight in ordered:
        cumulative+=weight
        if cumulative>=cutoff:
            return value
    return ordered[-1][0]

def adaptive_bracket(symbol, direction, rows):
    """Measure completed prior paths; current data only describes the regime.

    Velocity is observed absolute price displacement in ticks per second,
    not a count of exchange trades. Volume rate is interval aggressive
    buy + sell quantity per second, when both values are available.
    """
    tick=MARKETS[symbol][0]
    sign=1 if direction=='BUY' else -1
    unique={}
    for row in rows:
        price=number(row.get('price'))
        if price is None or price<=0: continue
        try:
            t=timestamp(row['timestamp'])
        except (KeyError,ValueError,TypeError):
            continue
        buy,sell=number(row.get('buy_volume')),number(row.get('sell_volume'))
        volume=buy+sell if buy is not None and sell is not None and min(buy,sell)>=0 else None
        unique[t]=(t,price,volume)
    points=sorted(unique.values())
    if not points: return None
    end=points[-1][0]
    points=[p for p in points if (end-p[0]).total_seconds()<=BRACKET_HISTORY_SECONDS][-BRACKET_LOOKBACK:]
    # Require a completed prior outcome and a distinct current observation.
    h=min(PATH_INTERVALS,(len(points)-2)//2)
    if h<1: return None

    def regime(path):
        dt=[(b[0]-a[0]).total_seconds() for a,b in zip(path,path[1:])]
        if not dt or min(dt)<=0: return None
        moves=[(b[1]-a[1])/tick for a,b in zip(path,path[1:])]
        duration=sum(dt)
        out={'velocity_ticks_per_second':sum(abs(x) for x in moves)/duration,
             'realized_volatility_ticks_per_sqrt_second':math.sqrt(sum(x*x for x in moves)/duration)}
        volumes=[p[2] for p in path[1:]]
        if all(v is not None for v in volumes):
            out['aggressive_volume_per_second']=sum(volumes)/duration
        return out

    current=regime(points[-h-1:])
    favorable,adverse=[],[]
    for i in range(h,len(points)-h-1):
        before=regime(points[i-h:i+1])
        if before is None: continue
        forward=[sign*(p[1]-points[i][1])/tick for p in points[i+1:i+h+1]]
        # Historical endpoints strictly precede the current signal.
        distance=sum(abs(math.log1p(current[k])-math.log1p(before[k]))
                     for k in current.keys() & before.keys())
        weight=1/(1+distance)
        favorable.append((max(0,*forward),weight))
        adverse.append((max(0,*[-v for v in forward]),weight))
    if not favorable: return None
    target=max(1,math.floor(weighted_quantile(favorable,FAVORABLE_QUANTILE)+1e-9))
    stop=max(1,math.ceil(weighted_quantile(adverse,ADVERSE_QUANTILE)-1e-9)+1)
    return {'target_ticks':target,'stop_ticks':stop,'method':'adaptive_empirical_excursion',
            'historical_paths':len(favorable),'path_intervals':h,'current_regime':current,
            'favorable_quantile':FAVORABLE_QUANTILE,'adverse_quantile':ADVERSE_QUANTILE}

def position_plan(signal, realized_pnl, target_ticks=4, stop_ticks=STOP_TICKS, bracket_context=None):
    """Calculate quantity after selecting the instrument-specific bracket."""
    symbol=signal['symbol']
    if symbol=='MNQ' and (target_ticks not in TARGET_TICKS or stop_ticks!=STOP_TICKS):
        raise ValueError("MNQ requires target 4, 5 or 6 ticks and stop 2 ticks")
    if not isinstance(target_ticks,int) or not isinstance(stop_ticks,int) or min(target_ticks,stop_ticks)<1:
        raise ValueError("Bracket distances must be positive whole ticks")
    if symbol!='MNQ' and (not bracket_context or bracket_context.get('method')!='adaptive_empirical_excursion'
                          or bracket_context.get('target_ticks')!=target_ticks or bracket_context.get('stop_ticks')!=stop_ticks):
        raise ValueError("Secondary instruments require their own observed adaptive bracket")
    tick,tick_value,point_value=MARKETS[symbol]
    entry=rounded_tick(float(signal['price']),tick)
    if entry<=0 or signal['direction'] not in ('BUY','SELL'):
        raise ValueError("Invalid signal")
    remaining=round(max(0,GOAL-float(realized_pnl)),2)
    if remaining==0: return None
    quantity=max(math.ceil(remaining/(target_ticks*tick_value)),
                 math.ceil(MIN_POSITION_VALUE/(entry*point_value)))
    max_quantity=math.ceil(remaining/(4*tick_value)) if symbol=='MNQ' else quantity
    if quantity>max_quantity:
        raise ValueError("Minimum position value conflicts with MNQ four-tick quantity maximum")
    sign=1 if signal['direction']=='BUY' else -1
    ratio=target_ticks/stop_ticks
    return dict(quantity=quantity,maximum_quantity=max_quantity,
                position_value=round(quantity*entry*point_value,2),
                entry_reference=entry,target_ticks=target_ticks,stop_ticks=stop_ticks,
                reward_ticks=target_ticks,risk_ticks=stop_ticks,
                tick_ratio=f'{target_ticks}:{stop_ticks}',reward_to_risk=f'{ratio:.6g}:1',
                reward_to_risk_multiplier=ratio,
                stop=rounded_tick(entry-sign*stop_ticks*tick,tick),
                target=rounded_tick(entry+sign*target_ticks*tick,tick),
                target_profit=round(quantity*target_ticks*tick_value,2),
                bracket_loss_at_stop=round(quantity*stop_ticks*tick_value,2),
                remaining_daily_goal=remaining,
                bracket_context=bracket_context or {'method':'MNQ_fixed_bracket'})

class Signals:
    def __init__(self, lookback=30):
        self.lookback=lookback
        self.history = defaultdict(lambda: deque(maxlen=max(lookback,BRACKET_LOOKBACK)))
        self.weights = {'execution':1., 'book':1., 'depletion':1., 'cvd':1., 'inventory':1.}

    def evaluate(self, row):
        symbol = str(row.get('symbol', '')).upper()
        contract = str(row.get('contract', '')).strip()
        price = number(row.get('price'))
        if symbol not in MARKETS or not contract or price is None or price <= 0: return None
        h = list(self.history[(symbol, contract)])[-self.lookback:]
        if h and timestamp(row['timestamp'])<=timestamp(h[-1]['timestamp']): return None
        buy, sell = number(row.get('buy_volume')), number(row.get('sell_volume'))
        bid, ask = number(row.get('bid_depth')), number(row.get('ask_depth'))
        cvd, vwap, poc = (number(row.get(k)) for k in ('cvd','vwap','poc'))
        f = {}
        if buy is not None and sell is not None and min(buy,sell)>=0 and buy+sell>0:
            f['execution'] = (buy-sell)/(buy+sell)
        if bid is not None and ask is not None and min(bid,ask)>=0 and bid+ask>0:
            f['book'] = (bid-ask)/(bid+ask)
        if bid is not None and ask is not None and min(bid,ask)>=0:
            bids = [number(r.get('bid_depth')) for r in h]
            asks = [number(r.get('ask_depth')) for r in h]
            bids = [v for v in bids if v is not None and v>=0]
            asks = [v for v in asks if v is not None and v>=0]
            if len(bids)>=3 and len(asks)>=3:
                bs, az = statistics.pstdev(bids), statistics.pstdev(asks)
                if bs>0 and az>0:
                    f['depletion'] = clamp(((bid-statistics.mean(bids))/bs - (ask-statistics.mean(asks))/az)/3)
        previous = next((number(r.get('cvd')) for r in reversed(h) if number(r.get('cvd')) is not None),None)
        if cvd is not None and previous is not None:
            delta = cvd-previous
            f['cvd'] = clamp(delta/max(abs(delta),abs(previous),1.))
        levels = [v for v in (vwap,poc) if v is not None and v>0]
        if levels: f['inventory'] = clamp(statistics.mean((price-v)/v for v in levels)*100)
        prices = [number(r.get('price')) for r in h]
        prices = [v for v in prices if v is not None and v>0]
        self.history[(symbol,contract)].append(dict(row))
        if not f: return None
        denominator = sum(abs(self.weights[k]) for k in f)
        if denominator<=0: return None
        score = sum(self.weights[k]*v for k,v in f.items())/denominator
        if score == 0: return None  # Exactly balanced evidence has no direction.
        # Estimate opportunity size from observed price changes, not a fixed
        # arbitrary profit-distance. This is a sizing estimate, NOT a forecast.
        changes = [abs(b-a) for a,b in zip(prices, prices[1:])]
        tick = MARKETS[symbol][0]
        estimated_move = max(tick, statistics.mean(changes)*max(1, len(changes)**0.5)) if changes else tick
        return {'timestamp':timestamp(row['timestamp']).isoformat(), 'symbol':symbol,
                'contract':contract,'price':price,'direction':'BUY' if score>=0 else 'SELL',
                'score':score,'features':f,'estimated_move_points':estimated_move,
                'gex_context':number(row.get('gex'))}

    def learn(self, signal, pnl):
        reward = clamp(pnl/GOAL)
        direction = 1 if signal['direction']=='BUY' else -1
        for k,v in signal['features'].items():
            self.weights[k] += 0.05*reward*direction*v
        magnitude = sum(abs(v) for v in self.weights.values())
        if magnitude: self.weights = {k:v/magnitude for k,v in self.weights.items()}

class ProtectionRequired(RuntimeError):
    def __init__(self, contract):
        self.contract=contract
        super().__init__('Verify or close affected position and reconcile its brackets')

class AgentBridge:
    """Concrete JSON bridge for the agent's existing connected tools.

    It produces a single action; it cannot independently call external tools.
    Only the executing agent can transmit the action using CrossTrade.
    The persisted intent remains unresolved until real broker evidence arrives.
    """
    def __init__(self, snapshot):
        self.data=snapshot
        self.action=None

    def snapshot(self):
        return self.data

    def submit_bracket(self, *, client_id, contract, side, quantity, stop_ticks, target_ticks):
        self.action=dict(action='SUBMIT_BRACKET', account=DEMO_ACCOUNT,
                         destination='tradovate', client_id=client_id,
                         contract=contract, side=side, quantity=quantity,
                         stop_ticks=stop_ticks, target_ticks=target_ticks)
        return {'client_id':client_id,'status':'ACTION_PREPARED'}

    def flatten(self, contract):
        self.action=dict(action='VERIFY_OR_CLOSE_POSITION',account=DEMO_ACCOUNT,
                         destination='tradovate',contract=contract)
        raise ProtectionRequired(contract)

class Engine:
    def __init__(self, connector:AgentBridge):
        self.connector=connector
        self.signals=Signals()
        self.day=None
        self.entries={}
        self.seen=set()
        self.learned=set()
        self.rejected_observations=[]
        if STATE.exists():
            state=json.loads(STATE.read_text())
            self.day=state.get('day')
            self.entries=state.get('entries',{})
            self.seen=set(state.get('seen',[]))
            self.learned=set(state.get('learned',[]))
            self.signals.weights.update(state.get('weights',{}))
            for item in state.get('history',[]):
                self.signals.history[(item['symbol'],item['contract'])].extend(item['rows'])

    def save(self):
        payload={'day':self.day,'entries':self.entries,'seen':sorted(self.seen),
                 'learned':sorted(self.learned),'weights':self.signals.weights,
                 'history':[{'symbol':k[0],'contract':k[1],'rows':list(v)}
                            for k,v in self.signals.history.items()]}
        tmp=STATE.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload,indent=2))
        tmp.replace(STATE)

    def refresh_day(self, now):
        day=now.astimezone(TZ).date().isoformat()
        if self.day!=day:
            if any(e['status'] in ('INTENT','UNKNOWN','OPEN') for e in self.entries.values()):
                raise RuntimeError('Previous-day order unresolved: reconcile first')
            self.day=day; self.entries={}; self.seen=set(); self.save()

    def reconcile(self, snap):
        for key in ('positions','orders','fills','realized_pnl_today'):
            if key not in snap: raise ValueError('Missing broker field: '+key)
        pnl=number(snap['realized_pnl_today'])
        if pnl is None: raise ValueError('Unverified realized P&L')
        orders={o['client_id']:o for o in snap['orders']}
        for oid,e in self.entries.items():
            if e['status'] == 'CLOSED':
                continue
            closed = next((f for f in snap['fills'] if f.get('client_id')==oid
                           and f.get('closed') is True), None)
            if closed is not None:
                realized=number(closed.get('realized_pnl'))
                if realized is None: raise ValueError('Closed trade missing realized P&L')
                e['status']='CLOSED'; e['realized_pnl']=realized; e['exit_confirmation']=closed
                if oid not in self.learned:
                    self.signals.learn(e['signal'],realized)
                    self.learned.add(oid)
                continue
            o=orders.get(oid)
            if o and o.get('status') in ('REJECTED','CANCELLED','EXPIRED'):
                if o.get('filled_quantity') == 0:
                    e['status']='REJECTED'
                else:
                    e['status']='UNKNOWN'
            elif o and o.get('status') in ('FILLED','PARTIALLY_FILLED'):
                e['status']='OPEN'
                if o.get('bracket_active') is not True:
                    self.connector.flatten(e['contract'])
                    raise RuntimeError('Protective bracket not confirmed; flatten requested')
        self.save()
        return pnl

    def on_observation(self, row):
        """Compatibility entry for a single-market observation cycle."""
        return self.on_cycle([row])

    def on_cycle(self, rows):
        """Evaluate all available markets together; MNQ wins simultaneous signals."""
        self.rejected_observations=[]
        now=datetime.now(timezone.utc)
        snap=self.connector.snapshot()
        if snap.get('account') != DEMO_ACCOUNT or snap.get('environment') != 'demo':
            raise RuntimeError('Only the designated Tradovate demo account is supported')
        if snap.get('live_copier_enabled') is not False:
            raise RuntimeError('Demo-only routing not verified')
        pnl=self.reconcile(snap)
        self.refresh_day(now)
        candidates=[]
        active_contracts=snap.get('active_contracts')
        if not isinstance(active_contracts,dict): active_contracts={}
        verified_rows=[]
        for index,row in enumerate(rows):
            if not isinstance(row,dict):
                self.rejected_observations.append(dict(index=index,reason='INVALID_OBSERVATION',row=row))
                continue
            try:
                observed=timestamp(row['timestamp'])
            except (KeyError,TypeError,ValueError,OverflowError):
                self.rejected_observations.append(dict(index=index,reason='UNVERIFIED_TIMESTAMP',row=dict(row)))
                continue
            symbol=str(row.get('symbol','')).upper()
            contract=row.get('contract')
            if (symbol not in MARKETS or not isinstance(contract,str) or not contract.strip()
                    or active_contracts.get(symbol)!=contract
                    or sum(value==contract for value in active_contracts.values())!=1):
                self.rejected_observations.append(dict(index=index,reason='UNVERIFIED_SYMBOL_CONTRACT',row=dict(row)))
                continue
            verified_rows.append((observed,row))
        for observed,row in sorted(verified_rows,key=lambda item:item[0]):
            if observed>now or (now-observed).total_seconds()>20: continue
            key=uid(str(row.get('symbol','')).upper(),row.get('contract'),observed.isoformat())
            if key in self.seen: continue
            self.seen.add(key)
            signal=self.signals.evaluate(row)
            if signal is not None:
                candidates.append(signal)
        self.save()
        if pnl>=GOAL: return {'status':'DAILY_GOAL_REACHED','realized_pnl':pnl}
        used=sum(e['status']!='REJECTED' for e in self.entries.values())
        # Broker history prevents resetting the daily entry count by restarting.
        broker_used=snap.get('entry_count_today')
        if type(broker_used) is not int or broker_used<0:
            return {'status':'BROKER_SNAPSHOT_UNVERIFIED','field':'entry_count_today'}
        used=max(used,broker_used)
        if used>=MAX_TRADES: return {'status':'DAILY_TRADE_LIMIT_REACHED','entry_count':used}
        if any(e['status'] in ('INTENT','UNKNOWN','OPEN') for e in self.entries.values()): return {'status':'RECONCILE_EXISTING_ORDER'}
        positions=snap['positions']
        if not isinstance(positions,list):
            return {'status':'BROKER_SNAPSHOT_UNVERIFIED','field':'positions'}
        quantities=[]
        for position in positions:
            raw=position.get('quantity') if isinstance(position,dict) else None
            try:
                quantity=number(raw) if type(raw) in (int,float) else None
            except OverflowError:
                quantity=None
            if quantity is None:
                return {'status':'BROKER_SNAPSHOT_UNVERIFIED','field':'positions.quantity'}
            quantities.append(quantity)
        if any(quantity!=0 for quantity in quantities): return {'status':'MONITOR_EXISTING_POSITION'}
        working=snap.get('working_entry_orders')
        if type(working) is not int or working<0:
            return {'status':'BROKER_SNAPSHOT_UNVERIFIED','field':'working_entry_orders'}
        if working!=0:
            return {'status':'RECONCILE_EXISTING_ORDER'}
        if not candidates: return {'status':'SAMPLE_AGAIN','reason':'No directional observation'}
        newest={}
        for candidate in candidates:
            newest[(candidate['symbol'],candidate['contract'])]=candidate
        signal=min(newest.values(),key=lambda x:(x['symbol']!='MNQ',-abs(x['score']),PRIORITY.index(x['symbol'])))
        if signal['symbol']=='MNQ':
            tick=MARKETS['MNQ'][0]
            target_ticks=max(4,min(6,round(signal['estimated_move_points']/tick)))
            stop_ticks=STOP_TICKS
            plan=position_plan(signal,pnl,target_ticks,stop_ticks)
        else:
            history=self.signals.history[(signal['symbol'],signal['contract'])]
            bracket=adaptive_bracket(signal['symbol'],signal['direction'],history)
            if bracket is None:
                return {'status':'BRACKET_NEEDS_HISTORY','symbol':signal['symbol'],
                        'contract':signal['contract'],'signal':signal}
            target_ticks=bracket['target_ticks']
            stop_ticks=bracket['stop_ticks']
            plan=position_plan(signal,pnl,target_ticks,stop_ticks,bracket)
        quantity=plan['quantity']
        remaining=plan['remaining_daily_goal']
        stop,target=plan['stop'],plan['target']
        # These are execution feasibility checks, not indicator thresholds.
        allowed=snap.get('max_order_quantity',{}).get(signal['contract'])
        if not isinstance(allowed,int) or quantity>allowed or snap.get('account_execution_permitted') is not True:
            return {'status':'POSITION_NOT_EXECUTABLE_WITH_VERIFIED_LIMITS',
                    'signal':signal,'plan':plan,'trade_number':used+1}
        client_id=uid(self.day,signal['contract'],signal['timestamp'],signal['direction'])
        self.entries[client_id]={'status':'INTENT','contract':signal['contract'],'signal':signal,
            'quantity':quantity,'goal_remaining':remaining,'stop':stop,'target':target,'plan':plan}
        self.save()
        try:
            result=self.connector.submit_bracket(client_id=client_id,contract=signal['contract'],
                side=signal['direction'],quantity=quantity,stop_ticks=stop_ticks,target_ticks=target_ticks)
            if result.get('client_id')!=client_id: raise RuntimeError('CrossTrade client ID mismatch')
            self.entries[client_id]['status']='UNKNOWN'
            self.save()
        except Exception:
            self.entries[client_id]['status']='UNKNOWN'
            self.save()
            raise
        return {'trade_number':used+1,'symbol':signal['symbol'],'contract':signal['contract'],
            'direction':signal['direction'],'quantity':quantity,
            'position_value':plan['position_value'], 'plan':plan,
            'anticipated_move_points':signal['estimated_move_points'],
            'stop':stop,'target':target,'remaining_daily_goal':remaining,
            'client_id':client_id,'status':'ORDER_ACTION_PREPARED'}

def self_test():
    for direction in ('BUY','SELL'):
        signal={'symbol':'MNQ','price':22000,'direction':direction}
        for ticks, q, loss in ((4,750,750),(5,600,600),(6,500,500)):
            p=position_plan(signal,0,ticks)
            assert p['quantity']==q and p['target_profit']==1500
            assert p['bracket_loss_at_stop']==loss
            assert p['tick_ratio']==f'{ticks}:2'
            assert p['reward_to_risk']=={4:'2:1',5:'2.5:1',6:'3:1'}[ticks]
            assert p['reward_to_risk_multiplier']==ticks/2
            assert abs(p['entry_reference']-p['stop'])==0.5
            assert abs(p['entry_reference']-p['target'])==ticks*0.25
            assert (p['target']>p['entry_reference'])==(direction=='BUY')
        assert position_plan(signal,750,4)['quantity']==375
        assert position_plan(signal,1500,4) is None
    assert MAX_TRADES==3 and PRIORITY[0]=='MNQ'
    from datetime import timedelta
    start=datetime(2026,1,1,tzinfo=timezone.utc)
    def example(scale, direction):
        values=[0,1,-1,3,2,6,5,9,7,12,10,15,14,19,17,22]
        sign=1 if direction=='BUY' else -1
        return [dict(timestamp=(start+timedelta(seconds=5*i)).isoformat(),
                     price=6000+sign*x*.25*scale,buy_volume=20*scale,sell_volume=10*scale)
                for i,x in enumerate(values)]
    for side in ('BUY','SELL'):
        slow=adaptive_bracket('ES',side,example(1,side))
        fast=adaptive_bracket('ES',side,example(4,side))
        assert fast['target_ticks']>slow['target_ticks']
        assert fast['stop_ticks']>slow['stop_ticks']
        assert fast['current_regime']['aggressive_volume_per_second']>slow['current_regime']['aggressive_volume_per_second']
        signal=dict(symbol='ES',price=6000,direction=side)
        p=position_plan(signal,0,fast['target_ticks'],fast['stop_ticks'],fast)
        assert p['target_profit']>=1500
        assert p['reward_to_risk_multiplier']==fast['target_ticks']/fast['stop_ticks']
        assert (p['target']>p['entry_reference'])==(side=='BUY')
        assert (p['stop']<p['entry_reference'])==(side=='BUY')
    assert adaptive_bracket('ES','BUY',[]) is None
    return "Passed: MNQ fixed sizing; secondary adaptive distances; volume, tick velocity and volatility; BUY/SELL and ratio math."

def cycle_from_json(payload):
    """Return one local decision plus rejected input rows for recovery.

    An unreadable timestamp is never guessed. A caller can retain the rejected
    rows, recover the authoritative event from the original feed, and provide
    the corrected event in a later input. The engine does not fetch, persist,
    or replay rejected rows itself; standard freshness and dedupe still apply.
    """
    bridge=AgentBridge(payload['snapshot'])
    engine=Engine(bridge)
    try:
        decision=engine.on_cycle(payload['rows'])
    except ProtectionRequired:
        decision={'status':'VERIFY_OR_CLOSE_POSITION'}
    return {'decision':decision,'next_action':bridge.action,
            'rejected_observations':engine.rejected_observations}

def main():
    import argparse
    parser=argparse.ArgumentParser(description='Adaptive Futures v14: agent execution bridge')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--cycle',type=Path,help='JSON input containing snapshot and rows')
    parser.add_argument('--plan',action='store_true',help='Arithmetic inspection only')
    parser.add_argument('--symbol',choices=PRIORITY,default='MNQ')
    parser.add_argument('--price',type=float)
    parser.add_argument('--direction',choices=('BUY','SELL'),default='BUY')
    parser.add_argument('--realized',type=float,default=0)
    parser.add_argument('--ticks',type=int,choices=TARGET_TICKS,default=4,help='MNQ only')
    parser.add_argument('--history',type=Path,help='Observed same-contract JSON rows for secondary bracket')
    args=parser.parse_args()
    if args.self_test:
        print(self_test())
    elif args.cycle:
        print(json.dumps(cycle_from_json(json.loads(args.cycle.read_text())),indent=2))
    elif args.plan and args.price is not None:
        signal=dict(symbol=args.symbol,price=args.price,direction=args.direction)
        if args.symbol=='MNQ':
            plan=position_plan(signal,args.realized,args.ticks)
        else:
            if args.history is None:
                parser.error('--history required to calculate a secondary instrument bracket')
            history=json.loads(args.history.read_text())
            bracket=adaptive_bracket(args.symbol,args.direction,history)
            if bracket is None:
                parser.error('Insufficient completed paths in history')
            plan=position_plan(signal,args.realized,bracket['target_ticks'],bracket['stop_ticks'],bracket)
        print(json.dumps(plan,indent=2))
    else:
        parser.print_help()

if __name__=='__main__':
    main()
