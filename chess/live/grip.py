"""Bounded stationary-jaw diagnostic for the existing Sorbonne URCap."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
from basketball_policy.robot import Driver, ready, state, verify

REGISTERS = ("ACT", "STA", "FLT", "GTO", "SPE", "FOR", "PRE", "POS", "OBJ", "COU")
SPEED = 12
TARGETS = (239, 247, 255)


def report(event, **data):
    print(json.dumps({"event": event, **data}), flush=True)


def log(event, **data):
    if event in ("close_command", "load"):
        report(event, **data)


def read_lines():
    return [f'textmsg("@_{name}:",socket_get_var("{name}","bb"))' for name in REGISTERS]


def socket_script(lines):
    return "\n".join(
        [
            'if socket_open("127.0.0.1",63352,"bb"):',
            *["  " + line for line in lines],
            '  socket_close("bb")',
            "else:",
            '  textmsg("@_FAIL_CONNECT")',
            "end",
        ]
    )


def sample_state(driver, joints):
    return driver.command(joints, socket_script(read_lines()))


def activate(driver, joints):
    body = [
        'if socket_get_var("ACT","bb")==0 and socket_get_var("STA","bb")==0 and socket_get_var("FLT","bb")==0 and socket_get_var("GTO","bb")==0:',
        f'  socket_set_var("SPE",{SPEED},"bb")',
        '  socket_set_var("FOR",0,"bb")',
        "  sleep(0.15)",
        f'  if socket_get_var("SPE","bb")=={SPEED} and socket_get_var("FOR","bb")==0:',
        '    socket_set_var("ACT",1,"bb")',
        "    local attempt = 0",
        '    while attempt<100 and socket_get_var("STA","bb")!=3 and socket_get_var("FLT","bb")<8:',
        "      sleep(0.065)",
        "      attempt = attempt + 1",
        "    end",
        "  else:",
        '    textmsg("@_FAIL_SETTINGS")',
        "  end",
        "else:",
        '  textmsg("@_FAIL_ACTIVATION_STATE")',
        "end",
        *read_lines(),
    ]
    return driver.command(joints, socket_script(body))


def run_station(driver, joints, target, previous, release=False, resume_open=False):
    assert 0 <= target <= 255 and 0 <= previous <= 255
    if resume_open:
        assert not release
        obj_guard = '(socket_get_var("GTO","bb")==0 and socket_get_var("COU","bb")==0 and (socket_get_var("OBJ","bb")==0 or socket_get_var("OBJ","bb")==3))'
    elif release:
        obj_guard = '(socket_get_var("OBJ","bb")==3 or socket_get_var("OBJ","bb")==2)'
    else:
        obj_guard = 'socket_get_var("OBJ","bb")==3'
    body = [
        'local p = socket_get_var("POS","bb")',
        'if socket_get_var("ACT","bb")==1 and socket_get_var("STA","bb")==3 and socket_get_var("FLT","bb")==0 and '
        + obj_guard
        + " and norm(p-"
        + str(previous)
        + ")<=2:",
        f'  socket_set_var("SPE",{SPEED},"bb")',
        '  socket_set_var("FOR",0,"bb")',
        "  sleep(0.13)",
        f'  if socket_get_var("SPE","bb")=={SPEED} and socket_get_var("FOR","bb")==0:',
        '    textmsg("@_GO:",1)',
        f'    socket_set_var("POS",{target},"bb")',
        '    socket_set_var("GTO",1,"bb")',
        "    sleep(0.04)",
        "    local i = 0",
        "    local steady = 0",
        "    while i<120 and steady<3:",
        '      local m = socket_get_var("POS","bb")',
        '      local c = socket_get_var("COU","bb")',
        '      local o = socket_get_var("OBJ","bb")',
        '      local f = socket_get_var("FLT","bb")',
        '      local pre = socket_get_var("PRE","bb")',
        "      if m<0 or m>255 or c<0 or c>255 or o<0 or o>3 or f!=0:",
        '        socket_set_var("GTO",0,"bb")',
        '        textmsg("@_FAIL_READ")',
        "        steady = 3",
        "      else:",
        '        textmsg("@_LOAD:",m*10000+o*1000+c)',
        f"        if pre=={target} and o!=0 and i>=3:",
        "          steady = steady + 1",
        "        else:",
        "          steady = 0",
        "        end",
        "      end",
        "      sleep(0.04)",
        "      i = i + 1",
        "    end",
        "    if steady<3:",
        '      socket_set_var("GTO",0,"bb")',
        '      textmsg("@_FAIL_TIMEOUT")',
        "    end",
        "  else:",
        '    textmsg("@_FAIL_SETTINGS")',
        "  end",
        "else:",
        '  textmsg("@_FAIL_STATE")',
        "end",
        *read_lines(),
    ]
    return driver.command(joints, socket_script(body))
