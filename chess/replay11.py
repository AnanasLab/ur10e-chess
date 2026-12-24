"""Both sides of the recorded game. PGN supplies moves and identity history."""
import json,time
import chess,chess.pgn,real_clock
from real_io import HERE
from game import remember
from players import expected
from play_real import snapshot,plan_actions,require,execute_turn
from play_real import read_position,finish_session

def game(number=11):
    with (HERE/f'match{number}/game.pgn').open() as f:g=chess.pgn.read_game(f)
    require(g is not None and not g.errors and g.headers['Round']==str(number) and g.headers['Result']=='0-1','Ошибка PGN')
    moves=list(g.mainline_moves())
    require(len(moves)=={6:50,11:136}[number] and g.board()==chess.Board(),'Неполная партия')
    return moves

def measured(b,d):
    # Every square and colour must match. A known piece keeps its identity
    # across a scripted transfer. Even then its centre and yaw come from vision.
    wanted=expected(b)
    got=d['pieces']
    bad=[s for s in sorted(set(wanted)|set(got)) if s not in wanted or s not in got or wanted[s].isupper()!=got[s]['symbol'].isupper()]
    require(not bad,'Проверьте положение фигур на '+', '.join(bad))
    pieces={}
    for s,k in wanted.items():
        o=got[s]
        if o['symbol']!=k:
            require(b.ply()>0,f"Начальная расстановка не подтверждена на {s}. Ожидается {k}, камера видит {o['symbol']}")
            alt=d.get('alternatives',{}).get(s,{}).get(k)
            if alt is None:
                other=d.get('other_piece_view',{}).get('pieces',{}).get(s)
                if other is not None and other['symbol']==k:
                    alt=other
            require(alt is not None,f'Нет измерения {k} на {s}')
            print(f'{s} камера {o["symbol"]}, по истории {k}. Использую измеренный контур {k}.',flush=True)
            o=alt
        pieces[s]=o
    point = real_clock.raised_target(d) if "clock" in d else d["point"]
    return dict(d,pieces=pieces,point=point)

def resume_board(moves, raw):
    # Recover castling rights and move history from the recorded game.
    # Require a unique match. Never guess which occurrence of a repeat to play.
    observed = {s: o["symbol"].isupper() for s, o in raw["pieces"].items()}
    b = chess.Board()
    matches = []
    for move in [None] + moves:
        if move is not None:
            b.push(move)
        if b.turn == raw["white_turn"] and observed == {
            s: k.isupper() for s, k in expected(b).items()
        }:
            matches.append(b.copy())
    require(len(matches) == 1, "Не удалось однозначно определить полуход по расстановке и часам")
    return matches[0]


def run(link,folder,live,number=11,*,resume=False,limit=None):
    moves=game(number)
    b=chess.Board();reserved=[]; previous=b.copy()
    while True:
        if getattr(link, "active_views", False) is True:
            def recover(d):
                try:
                    return resume_board(moves, d)
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from exc
            b, d = read_position(link, folder, reserved, previous, journal=b,
                                 resume=recover if resume else None, capture=snapshot)
        else:
            raw = snapshot(link, reserved, folder)
            if resume:
                b = resume_board(moves, raw)
            require(raw["white_turn"] == b.turn, "Часы не соответствуют стороне партии")
            d = measured(b, raw)
        i = b.ply()
        move = moves[i] if i < len(moves) else None
        if resume:
            print(f"По камерам совпало положение после {i} полуходов.", flush=True)
            link.request('marker',data=dict(status='resumed',ply=i,fen=b.fen()))
            resume = False
        if move is None:
            link.request('marker',data=dict(status='finished',ply=i,fen=b.fen()))
            print(f'Партия завершена. {len(moves)} полуходов, 0–1. Финальная расстановка и часы проверены.')
            return
        label=str(b.fullmove_number)+('.' if b.turn else '…')+b.san(move)
        print(f'{i+1}/{len(moves)}   {label}',flush=True)
        actions,plans=plan_actions(link,b,move,d)
        (folder/f'{i+1:03}.plan').write_text(json.dumps(plans))
        link.request('marker',data=dict(status='planned',ply=i+1,move=move.uci(),san=label,fen=b.fen()))
        result=(execute_turn(link,actions,d,folder,white=b.turn) if live
                else link.request('verify_only',white=b.turn))
        if result.get('rescan'):
            # Station discarded the plan before sending any motion. Reobserve
            # both board and clock, keeping the same PGN ply.
            print('Обновляю кадры доски и часов перед ходом.', flush=True)
            continue
        if not live:
            print('Следующий ход и нажатие проверены без движения.')
            return
        for _,seen,s,dst,z in actions:remember(reserved,seen,s,dst,z)
        previous = b.copy()
        b.push(move)
        link.request('marker',data=dict(status='executed',ply=i+1,fen=b.fen()))
        with (folder/'moves.txt').open('a') as f:print(label,b.fen(),file=f)
        if limit is not None:
            limit -= 1
            if not limit:
                finish_session(link,folder,b)
                link.request("marker",data=dict(status="finished" if b.ply()==len(moves) else "paused",
                                                ply=b.ply(),fen=b.fen()))
                return
