
from dataclasses import dataclass

@dataclass
class RiskContext:
    device_trust: float = 0.0  # [-1..+1], higher is safer
    ip_reputation: float = 0.0 # [-1..+1]
    geo_distance_km: float = 0.0
    recent_sim_swap_days: int = 9999
    prev_failed_logins: int = 0

def score_risk(ctx: RiskContext) -> float:
    # Simple heuristic: base on reputation + device + geo + sim swap + failures
    score = 0.0
    score -= ctx.device_trust * 0.5
    score -= ctx.ip_reputation * 0.4
    score += min(ctx.geo_distance_km / 2000.0, 1.0) * 0.3
    if ctx.recent_sim_swap_days <= 7:
        score += 0.5
    score += min(ctx.prev_failed_logins/5.0, 1.0)*0.3
    return max(0.0, min(1.0, score))

def decision(pad_spoof_prob: float, risk_score: float) -> str:
    """Return next step: 'allow', 'step_up_mfa', or 'deny'"""
    # Combine PAD + risk
    if pad_spoof_prob >= 0.8:
        return "deny"
    if risk_score >= 0.6 or pad_spoof_prob >= 0.5:
        return "step_up_mfa"
    return "allow"
