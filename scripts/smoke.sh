#!/usr/bin/env bash
# API smoke test with curl. Usage: scripts/smoke.sh [base_url] [demo_code]
#   scripts/smoke.sh http://127.0.0.1:8000
#   scripts/smoke.sh https://your-app.vercel.app my-demo-code
set -euo pipefail
BASE="${1:-http://127.0.0.1:8000}"
CODE="${2:-}"
AGENT="cart-recovery"
hdr=(-H "Content-Type: application/json")
[[ -n "$CODE" ]] && hdr+=(-H "X-Demo-Code: $CODE")

echo "== health";  curl -fsS "$BASE/api/health"; echo
echo "== phone";   curl -fsS "$BASE/api/phone/status" | python3 -c 'import json,sys;s=json.load(sys.stdin);print(" enabled:",s["enabled"],"outbound:",s["outbound"],"missing:",", ".join(s["missing"]) or "-")'
echo "== agents";  curl -fsS "$BASE/api/agents" | python3 -c 'import json,sys;[print(" -",a["id"],"/",a["persona"]["name"]) for a in json.load(sys.stdin)]'

turn() { # $1=history json, $2=state token or null, $3=user text
  python3 -c 'import json,sys;print(json.dumps({"history":json.loads(sys.argv[1]),"state":None if sys.argv[2]=="null" else sys.argv[2],"user_text":sys.argv[3]}))' "$1" "$2" "$3" \
    | curl -fsSN "${hdr[@]}" --data-binary @- "$BASE/api/agents/$AGENT/turn"
}

echo "== turn 1 (greeting, streamed)"
OUT=$(turn '[]' null '' | tee /dev/stderr)
TOKEN=$(printf '%s' "$OUT" | sed -n 's/^data: //p' | python3 -c 'import json,sys;print([json.loads(l) for l in sys.stdin if l.strip()][-2]["token"])')
REPLY=$(printf '%s' "$OUT" | sed -n 's/^data: //p' | python3 -c 'import json,sys;print([json.loads(l) for l in sys.stdin if l.strip()][-1]["reply"])')
HIST=$(python3 -c 'import json,sys;print(json.dumps([{"role":"assistant","content":sys.argv[1]}]))' "$REPLY")

echo; echo "== turn 2 (user: Sure -> expect get_cart tool event)"
OUT2=$(turn "$HIST" "$TOKEN" "Sure"); echo "$OUT2"
grep -q '"name": "get_cart"' <<<"$OUT2" && echo "OK: get_cart called" || { echo "FAIL: no get_cart"; exit 1; }

echo; echo "== opt-out (deterministic guardrail)"
OUT3=$(turn "$HIST" "$TOKEN" "Please stop calling me")
grep -q '"opted_out": true' <<<"$OUT3" && echo "OK: opted out" || { echo "FAIL: opt-out"; exit 1; }
