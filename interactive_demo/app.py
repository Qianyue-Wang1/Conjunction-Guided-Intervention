"""Launch from the repository root with streamlit run interactive_demo/app.py."""
import sys
from html import escape
from pathlib import Path
from time import perf_counter

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interactive_demo.session import Run, OPTIONS, answer, score

st.set_page_config(page_title="Think-with-me", layout="wide")
state = st.session_state
state.setdefault("run", None)
state.setdefault("history", [])
state.setdefault("question", "")
state.setdefault("reference", "")
run = state.run
active = run is not None and not all(t.done for t in run.tracks)
en = st.query_params.get("lang", "zh") == "en"


def t(zh, english):
    return english if en else zh


labels = {
    "连接中": "Connecting", "生成答案": "Finalizing", "推理中": "Reasoning",
    "已完成": "Complete", "等待人工反馈": "Your turn", "Judge 评估中": "Reviewing",
    "运行失败": "Failed", "已停止": "Stopped", "自动 Judge": "Auto judge",
    "人工反馈": "Human feedback", "给出答案": "Finalize", "继续推理": "Continue",
    "局部修正": "Correct", "换个思路": "Try another approach",
    "达到反馈上限，生成答案": "Feedback limit reached · Finalizing",
    "人工反馈已超时。": "Feedback timed out.", "Judge 未返回反馈。": "Empty judge response.",
    "生成流提前断开，请检查目标模型服务。": "Stream interrupted. Check the backbone server.",
    "已达到上下文或生成长度上限。": "Context or generation limit reached.",
    "题目": "Question", "反馈方式": "Mode", "交互秒": "Interactive (s)", "原生秒": "Baseline (s)",
    "参考": "Reference", "交互答案": "Interactive answer", "原生答案": "Baseline answer",
    "交互匹配": "Interactive match", "原生匹配": "Baseline match",
}


def local(text):
    return labels.get(text, text) if en else text


def feedback(text):
    label, sep, hint = text.partition(" · ")
    return local(label) + sep + hint


st.markdown("""
<style>
.stApp{background:#f3f6f8;color:#112836}
header[data-testid="stHeader"],#MainMenu,footer{display:none}
.block-container{max-width:1440px;padding:1.1rem 2.5rem 3rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stVerticalBlock"][data-border="true"]{background:white;border-color:#cedde2;border-radius:16px}
.stApp [data-testid="stWidgetLabel"] p,.stApp button p,.stApp [role="radiogroup"] p{font-size:17px;font-weight:650}
.stApp input,.stApp textarea{font-size:19px!important;line-height:1.5!important;color:#102738!important;background:#f5f8fa!important}
.stApp input::placeholder,.stApp textarea::placeholder{color:#526677!important}
[data-testid="stBaseButton-primary"]{background:#006a60;border:1px solid #006a60;border-radius:10px}
.brand,.track,.timing{display:flex;align-items:center;gap:12px}
.brand{font-size:30px;font-weight:750;letter-spacing:-1px}
.mark{background:#00695e;color:white;border-radius:12px;padding:0 11px}
.track{justify-content:space-between;font-size:23px;font-weight:750;border-top:4px solid;padding-top:12px}
.tag{font-size:16px;font-weight:650;padding:4px 12px;border-radius:20px;background:#eff4f6}
.timing{font-size:17px;color:#304b60;font-weight:600;margin-top:6px}
.timing b{font-size:25px;color:#102738;font-variant-numeric:tabular-nums}
.trace,.question,.answer{white-space:pre-wrap;overflow-wrap:anywhere;font-size:20px;line-height:1.65;font-weight:500;color:#102638}
.question{padding:14px 20px;background:white;border-left:5px solid #00695e;border-radius:10px;font-weight:650;font-size:22px}
.note{margin:14px 0;padding:12px 16px;border-left:5px solid #007567;background:#def5ef;color:#004c44;border-radius:6px}
.answer{font-weight:750;font-size:24px;padding:12px 15px;background:#eef4f7;border-radius:10px}
.answer span{font-size:17px;margin-right:12px}
.empty{text-align:center;padding:38px;font-size:24px;color:#546c80}
@media(max-width:700px){.block-container{padding:1rem}.brand{font-size:24px}}
</style>""", unsafe_allow_html=True)

title, view, lang = st.columns([5, 2, 1.5], vertical_alignment="center")
title.markdown('<div class="brand"><span class="mark">⇄</span> Think-with-me</div>', unsafe_allow_html=True)
present = view.toggle(t("展示模式", "Presentation"), key="present", disabled=run is None) and run is not None
if lang.button(t("English", "中文"), width="stretch"):
    st.query_params["lang"] = "zh" if en else "en"
    st.rerun()


def example():
    state.question = t("两根水管分别需要 6 小时和 8 小时注满水池。同时打开 2 小时后关闭第二根，还需多少小时？用小数作答。",
                       "Two pipes fill a pool in 6 and 8 hours respectively. After both run for 2 hours, the second is closed. How many more hours are needed? Give a decimal.")
    state.reference = "2.5"


# Streamlit discards hidden widgets. Restore their values from the editor snapshot.
if present:
    if "editor" not in state:
        state.editor = {k: state[k] for k in ("question", "reference", "mode", "compare") if k in state}
elif "editor" in state:
    for k, v in state.pop("editor").items():
        state[k] = v

compare = state.get("compare", True)
if not present:
    with st.container(border=True):
        left, right = st.columns([3, 2])
        mode = left.radio(t("反馈方式", "Feedback"), ["自动 Judge", "人工反馈"], format_func=local,
                          key="mode", horizontal=True, disabled=active, label_visibility="collapsed")
        compare = right.toggle(t("原生对照", "Compare baseline"), value=True, key="compare", disabled=active)
        st.text_area(t("问题", "Question"), key="question", placeholder=t("输入问题…", "Enter a question…"),
                     height=92, disabled=active, label_visibility="collapsed")
        ref, sample, launch = st.columns([3, 1, 1.25], vertical_alignment="bottom")
        ref.text_input(t("参考答案", "Reference"), key="reference", label_visibility="collapsed",
                       placeholder=t("参考答案（可选）", "Reference answer (optional)"), disabled=active)
        sample.button(t("载入示例", "Example"), on_click=example, disabled=active, width="stretch")
        if active:
            if launch.button(t("停止", "Stop"), width="stretch"):
                run.cancel.set()
                state.run = None
                st.rerun()
        elif launch.button(t("开始推理  →", "Run  →"), type="primary", width="stretch"):
            if not state.question.strip():
                st.warning(t("请输入问题", "Enter a question"))
            else:
                state.run = Run(state.question.strip(), state.reference.strip(), mode == "人工反馈", compare)
                state.run.launch()
                st.rerun()


def submit_review(track, key):
    choice = state[key+"v"]
    note = state[key+"h"] if choice in list(OPTIONS)[2:] else ""
    track.waiting = False
    track.replies.put((choice, note))


def panel(track, interactive):
    name = t("交互推理", "Interactive") if interactive else t("原生推理", "Baseline")
    color = "#00685c" if interactive else "#374e96"
    status = local(track.status) if track else t("待开始", "Ready")
    with st.container(border=True):
        st.markdown(f'<div class="track" style="color:{color}">{name}<span class="tag">{status}</span></div>', unsafe_allow_html=True)
        if track:
            elapsed = (track.elapsed if track.done else perf_counter() - track.start) if track.start else 0
            count = len(track.feedback)
            extra = t(f"{count} 次反馈", f"Feedback · {count}") if interactive else ""
            st.markdown(f'<div class="timing"><b>{elapsed:.2f} s</b>{extra}</div>', unsafe_allow_html=True)
        if track and track.error:
            st.error(" · ".join(local(part) for part in track.error.split(" · ")))
        tag = t("反馈", "Feedback")
        content = ""
        if track:
            start = 0
            for i, (end, reason, verdict) in enumerate(track.feedback.copy(), 1):
                content += escape(track.text[start:end])
                content += f'<div class="note"><b>{tag} {i} · {escape(reason.strip())}</b><br>{escape(feedback(verdict))}</div>'
                start = end
            content += escape(track.text[start:])
        if content and not track.done and not track.waiting:
            tail = escape(track.text[-400:])
            if track.feedback:
                last = escape(feedback(track.feedback[-1][2]))
                tail = f'<div class="note">{tag} · {last}</div>' + tail
            content = tail
        if track and track.done and not track.error:
            value = answer(track.text)
            result = ""
            if run.reference:
                result = t(" ✓ 匹配", " ✓ Match") if score(track.text, run.reference) else t(" ✗ 未匹配", " ✗ Mismatch")
            label = t("最终答案", "Answer")
            st.markdown(f'<div class="answer"><span>{label}</span>{escape(value or "—")}<span>{result}</span></div>', unsafe_allow_html=True)
        if content:
            if present and track.done and (len(track.text) > 550 or len(track.feedback) > 1):
                if track.feedback:
                    end, reason, verdict = track.feedback[-1]
                    summary = (("… " if end > 155 else "") + escape(track.text[max(0,end-155):end]) +
                               f'<div class="note"><b>{tag} · {escape(reason.strip())}</b><br>{escape(feedback(verdict))}</div>' +
                               ("… " if len(track.text)-end > 180 else "") + escape(track.text[end:][-180:]))
                else:
                    summary = escape(track.text[:160]) + " … " + escape(track.text[-250:])
                st.markdown(f'<div class="trace">{summary}</div>', unsafe_allow_html=True)
                with st.expander(t("完整推理", "Full reasoning")):
                    st.markdown(f'<div class="trace">{content}</div>', unsafe_allow_html=True)
            else:
                with st.container(height=380 if present else 320):
                    st.markdown(f'<div class="trace">{content}</div>', unsafe_allow_html=True)
        elif not track or not track.error:
            st.markdown('<div class="empty">—</div>', unsafe_allow_html=True)
        if track and track.waiting:
            key = f"review_{id(run)}_{len(track.feedback)}"
            with st.form(key):
                st.radio(t("如何继续？", "Next step"), list(OPTIONS), format_func=local, index=1, horizontal=True, key=key+"v")
                st.text_input(t("修正建议", "Correction or new approach"), key=key+"h")
                st.form_submit_button(t("提交反馈", "Submit feedback"), type="primary",
                                      on_click=submit_review, args=(track, key))


@st.fragment(run_every=0.4 if active else None)
def display():
    if active and all(t.done for t in run.tracks):
        st.rerun()
    if run and (present or state.question.strip() != run.question):
        st.markdown(f'<div class="question">{escape(run.question)}</div>', unsafe_allow_html=True)
    count = len(run.tracks) if run else (2 if compare else 1)
    for i, col in enumerate(st.columns(count)):
        with col:
            panel(run.tracks[i] if run else None, i == 0)


display()
if run and not active and len(run.tracks) == 2 and not any(t.error for t in run.tracks):
    a, b = run.tracks
    if not getattr(run, "recorded", False):
        state.history.append({"题目": run.question, "反馈方式": "人工反馈" if run.human else "自动 Judge",
                              "交互秒": a.elapsed, "原生秒": b.elapsed, "参考": run.reference,
                              "交互答案": answer(a.text), "原生答案": answer(b.text),
                              "交互匹配": score(a.text, run.reference) if run.reference else None,
                              "原生匹配": score(b.text, run.reference) if run.reference else None})
        run.recorded = True
    ratio = b.elapsed / a.elapsed if a.elapsed else None
    if ratio is not None:
        label = t("交互推理加速比", "Interactive speedup")
        st.markdown(f'<div class="answer" style="text-align:center;color:#005f55">{label}　{ratio:.2f}×</div>', unsafe_allow_html=True)

if state.history and not present:
    with st.expander(t("会话统计", "Session results")):
        for label in ["自动 Judge", "人工反馈"]:
            rows = [r for r in state.history if r["反馈方式"] == label]
            if not rows:
                continue
            graded = [r for r in rows if r["参考"]]
            st.write(f"**{local(label)}** · {len(rows)} " + t("组对照", "pairs") + f" · {len(graded)} " + t("组评分", "graded"))
            cols = st.columns(4)
            for i, side in enumerate(["交互", "原生"]):
                name = t(side, ["Interactive", "Baseline"][i])
                cols[i].metric(name+t("平均耗时", " mean"), f'{sum(r[side+"秒"] for r in rows)/len(rows):.2f} s')
                cols[2+i].metric(name+t("匹配率", " match"), f'{sum(r[side+"匹配"] for r in graded)/len(graded):.1%}' if graded else "—")
        st.dataframe([{local(k): local(v) if k == "反馈方式" else v for k, v in row.items()}
                      for row in state.history], hide_index=True, width="stretch")
        if st.button(t("清空记录", "Clear history"), disabled=active):
            state.history = []
            st.rerun()
