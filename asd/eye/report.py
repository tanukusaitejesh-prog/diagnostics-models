"""
report.py — renders a clinician-facing HTML report for one screening result.

Design goals:
  - Lead with the screening outcome and what action it implies, not the number.
  - Make the uncertainty visible (band, data sufficiency, cohort context).
  - Give the clinician the oculomotor features that drove the result, in plain
    language, so the output is inspectable rather than a black-box verdict.
  - State plainly, more than once, that this is a screening aid and not a
    diagnosis.

The HTML is self-contained (inline CSS) so it prints cleanly and can be saved
or attached to a record without external assets.
"""
import datetime
import html


OUTCOME_STYLE = {
    "REFER":      ("#B23A32", "#FBEDEC", "Refer for formal assessment",
                   "The gaze pattern is consistent with the autism-associated profile "
                   "seen in the development cohort. Referral for a full diagnostic "
                   "evaluation is recommended."),
    "BORDERLINE": ("#B07A1E", "#FBF4E4", "Indeterminate — clinical judgement advised",
                   "The score falls in the range where the screening model does not "
                   "separate groups reliably. This result should not be read as either "
                   "reassuring or concerning on its own; combine it with clinical "
                   "observation, developmental history, and re-testing as indicated."),
    "NO REFER":   ("#2E6F4E", "#EAF4EE", "No referral indicated on this measure",
                   "The gaze pattern does not match the autism-associated profile on "
                   "this screening measure. This does not exclude autism; if clinical "
                   "concern exists, proceed with standard assessment regardless."),
    "NOT ASSESSABLE": ("#5A5A5A", "#F0F0F0", "Cannot be assessed by this model",
                   "This recording's gaze characteristics fall outside the range on "
                   "which the model was developed \u2014 most likely because the viewing "
                   "task differs from the cued-attention protocol used in development. "
                   "No screening score is issued. Proceed with standard clinical "
                   "assessment; a re-recording under the intended protocol may be "
                   "assessable."),
}


def _feature_rows(feats):
    rows = []
    for c in feats:
        direction = "higher than typical" if c["std_dev_from_typical"] > 0 else "lower than typical"
        mag = abs(c["std_dev_from_typical"])
        strength = "markedly" if mag >= 1.5 else ("moderately" if mag >= 0.7 else "slightly")
        rows.append(
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #eee'><b>{html.escape(c['label'])}</b>"
            f"<br><span style='color:#666;font-size:12px'>{html.escape(c['description'])}</span></td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #eee;white-space:nowrap'>"
            f"{strength} {direction}</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #eee;text-align:right;"
            f"font-variant-numeric:tabular-nums'>{c['std_dev_from_typical']:+.1f} SD</td></tr>")
    return "\n".join(rows)


def render_report(result, info, generated_by=None):
    o = result["outcome"]
    color, bg, action, expl = OUTCOME_STYLE[o]
    p = result["score"]
    q = result["data_sufficiency"]
    m = info["held_out_metrics"]
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Out-of-range sessions get the outcome title only: no explanation, no out-of-range box, no score.
    assessable = o != "NOT ASSESSABLE"
    expl_html = f'<div style="font-size:13px;color:#333">{html.escape(expl)}</div>' if assessable else ""

    quality_banner = ""
    if result["low_quality"]:
        quality_banner = (
            "<div style='background:#FBF4E4;border-left:4px solid #B07A1E;padding:10px 14px;"
            "margin:14px 0;font-size:13px'><b>Low recording quality.</b> Data sufficiency "
            f"({q:.2f}) is below the range in which this model was validated "
            f"({info['quality_flag_below']:.2f}). Interpret the result with added caution and "
            "consider re-recording under better conditions.</div>")

    # position marker on the band scale
    pos = max(0, min(100, p * 100))
    scale = (
        f"<div style='position:relative;height:34px;margin:10px 0 4px'>"
        f"<div style='position:absolute;left:0;width:{info['bands']['no_refer_below']*100:.0f}%;"
        f"height:14px;background:#EAF4EE;border-radius:3px 0 0 3px'></div>"
        f"<div style='position:absolute;left:{info['bands']['no_refer_below']*100:.0f}%;"
        f"width:{(info['bands']['refer_at_or_above']-info['bands']['no_refer_below'])*100:.0f}%;"
        f"height:14px;background:#FBF4E4'></div>"
        f"<div style='position:absolute;left:{info['bands']['refer_at_or_above']*100:.0f}%;right:0;"
        f"height:14px;background:#FBEDEC;border-radius:0 3px 3px 0'></div>"
        f"<div style='position:absolute;left:{pos:.1f}%;top:-3px;width:2px;height:20px;"
        f"background:#111'></div>"
        f"<div style='position:absolute;left:{pos:.1f}%;top:18px;transform:translateX(-50%);"
        f"font-size:11px;font-weight:600'>{p:.2f}</div></div>"
        f"<div style='display:flex;justify-content:space-between;font-size:11px;color:#777'>"
        f"<span>No referral</span><span>Indeterminate</span><span>Refer</span></div>")
    score_html = (
        f"<h3 style=\"font-size:14px;margin:20px 0 2px\">Screening score</h3>\n{scale}\n"
        "<p style=\"font-size:12px;color:#666;margin-top:10px\">\n"
        "The marker shows this participant's score on the screening scale. The\n"
        f"indeterminate band ({info['bands']['no_refer_below']:.2f}–{info['bands']['refer_at_or_above']:.2f})\n"
        "is the range in which, during validation, the model did not separate autistic and\n"
        "non-autistic children reliably.</p>") if assessable else ""

    feature_table = (
        "<table style='width:100%;border-collapse:collapse;font-size:13px;margin-top:6px'>"
        "<tr style='text-align:left;color:#555;font-size:12px'>"
        "<th style='padding:6px 10px'>Oculomotor feature</th>"
        "<th style='padding:6px 10px'>Relative to typical</th>"
        "<th style='padding:6px 10px;text-align:right'>Deviation</th></tr>"
        f"{_feature_rows(result['top_features'])}</table>")

    footer_by = f" · prepared by {html.escape(generated_by)}" if generated_by else ""

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Screening report — {html.escape(str(result['participant']))}</title></head>
<body style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:720px;
margin:24px auto;color:#1a1a1a;line-height:1.5">

<div style="border-bottom:2px solid #eee;padding-bottom:10px;margin-bottom:6px">
  <div style="font-size:12px;color:#888;letter-spacing:.05em;text-transform:uppercase">
    Gaze-based autism screening — clinician report</div>
  <div style="font-size:20px;font-weight:700;margin-top:4px">
    Participant: {html.escape(str(result['participant']))}</div>
  <div style="font-size:12px;color:#888">Generated {ts}{footer_by}</div>
</div>

<div style="background:{bg};border-left:5px solid {color};padding:14px 16px;margin:16px 0;
border-radius:0 4px 4px 0">
  <div style="font-size:13px;color:{color};font-weight:700;letter-spacing:.04em;
  text-transform:uppercase">{html.escape(o)}</div>
  <div style="font-size:17px;font-weight:600;margin:3px 0 6px">{html.escape(action)}</div>
  {expl_html}
</div>

{quality_banner}

{score_html}

<h3 style="font-size:14px;margin:22px 0 2px">What drove this result</h3>
<p style="font-size:12px;color:#666;margin:2px 0 4px">
The features below contributed most to this participant's score, expressed as
standard deviations from the typical (development-cohort) value. These are
oculomotor and pupillometric measures computed without reliance on screen
calibration; they are provided for clinical inspection, not as independent
findings.</p>
{feature_table}

<h3 style="font-size:14px;margin:22px 0 2px">Session &amp; model context</h3>
<table style="width:100%;border-collapse:collapse;font-size:13px">
<tr><td style="padding:5px 10px;color:#555;width:55%">Data sufficiency (recording quality)</td>
<td style="padding:5px 10px">{q:.2f}{' — below validated range' if result['low_quality'] else ''}</td></tr>
<tr><td style="padding:5px 10px;color:#555">Trials analysed</td>
<td style="padding:5px 10px">{result.get('n_trials','—')}</td></tr>
<tr><td style="padding:5px 10px;color:#555">Model held-out performance</td>
<td style="padding:5px 10px">AUC {m['auc']:.2f} (95% CI {m['auc_ci'][0]:.2f}–{m['auc_ci'][1]:.2f}),
sensitivity {m['sensitivity']:.2f}, specificity {m['specificity']:.2f}</td></tr>
<tr><td style="padding:5px 10px;color:#555">Development cohort</td>
<td style="padding:5px 10px">n={info['development']['n_train']} (model fitting),
n={info['development']['n_test']} (held-out test)</td></tr>
</table>

<div style="background:#f7f7f7;border-radius:4px;padding:12px 16px;margin:22px 0;font-size:12px;
color:#444">
<b>Important.</b> This is a screening aid, not a diagnostic instrument. It was
developed on a single-site cohort recorded with consumer webcams and validated
on a small held-out sample; performance in other settings is not established.
An indeterminate or elevated result is a prompt for clinical evaluation, never a
diagnosis. A non-elevated result does not exclude autism. All decisions remain
with the clinician.
</div>

<div style="font-size:11px;color:#aaa;border-top:1px solid #eee;padding-top:8px">
Model {html.escape(str(result.get('model_version','')))} ·
For research and screening support use.
</div>
</body></html>"""