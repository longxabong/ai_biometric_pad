
import argparse, requests, json
from .risk_engine import RiskContext, score_risk, decision

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="Path to face image for PAD")
    p.add_argument("--api", default="http://localhost:8000", help="API base URL")
    args = p.parse_args()

    # 1) PAD call
    with open(args.image, "rb") as f:
        resp = requests.post(f"{args.api}/predict/face", files={"file": f})
    if resp.status_code != 200:
        print("PAD call failed:", resp.text)
        return
    pad = resp.json()
    spoof_prob = pad["spoof_probability"]
    label = pad["label"]
    print(f"[PAD] label={label} spoof_prob={spoof_prob:.3f}")

    # 2) Risk context (example values — in practice populate from telemetry)
    ctx = RiskContext(
        device_trust=0.8,
        ip_reputation=0.5,
        geo_distance_km=120.0,
        recent_sim_swap_days=30,
        prev_failed_logins=0
    )
    r = score_risk(ctx)
    print(f"[RISK] score={r:.2f} (0 low .. 1 high)")

    # 3) Decision
    act = decision(spoof_prob, r)
    print(f"[DECISION] {act}")

if __name__ == "__main__":
    main()
