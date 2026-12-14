import html
import json
import os
import re
import time

import gradio as gr
import requests


def render_sources(sources):
    cards = []
    for source in sources:
        escape = lambda value: html.escape(str(value if value is not None else "Unknown"), quote=True)
        sid = escape(source["citation_id"])
        cards.append(f'''<details class="source-card" id="source-{sid}">
          <summary><span class="source-tag">{sid}</span> {escape(source.get("filename"))}
          <span class="source-page">Page {escape(source.get("page"))}</span></summary>
          <p class="source-meta">{escape(source.get("contract_type"))} · {escape(source.get("section_title"))}</p>
          <p>{escape(source.get("preview", ""))}</p>
          <small>Chunk {escape(source.get("chunk_id"))}</small></details>''')
    return '<div class="source-list">' + "".join(cards) + "</div>" if cards else "<p>No source excerpts returned.</p>"


def link_citations(answer):
    return re.sub(r"[\[\u3010\uff3b](S\d+)[\]\u3011\uff3d]", r"[\1](#source-\1)", answer)


def read_events(response):
    event, data = "message", []
    for line in response.iter_lines(chunk_size=1, decode_unicode=True):
        if not line:
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())


def process_query(query, filename=""):
    # Untouched optional Gradio textboxes can supply None rather than an empty string.
    query, filename = (query or "").strip(), (filename or "").strip()
    if not query:
        yield "", "", "Enter a contract question to begin."
        return
    yield "", "", "Searching contracts…"
    answer, sources, done = "", [], False
    endpoint = os.getenv("API_URI", "http://localhost:8000/query").rstrip("/")
    if not endpoint.endswith("/stream"):
        endpoint += "/stream"
    headers = {"Accept": "text/event-stream"}
    if os.getenv("API_KEY"):
        headers["X-API-Key"] = os.environ["API_KEY"]
    body = {"query": query, "top_k": 6,
            "filters": {"source_file": filename} if filename else {}}
    try:
        with requests.post(endpoint, json=body, headers=headers, stream=True, timeout=(5, 60)) as response:
            response.encoding = "utf-8"
            if not response.ok:
                message = response.json().get("detail", "The request could not be completed.")
                if not isinstance(message, str):
                    message = "Check the question and document filter."
                retry = response.headers.get("Retry-After")
                yield "", "", message + (f" Retry in {retry} seconds." if retry else "")
                return
            updated = 0.0
            for event, data in read_events(response):
                if event == "sources":
                    sources = data["sources"]
                elif event == "token":
                    answer += data["text"]
                    if time.monotonic() - updated < .05:
                        continue
                    updated = time.monotonic()
                elif event == "error":
                    retry = data.get("retry_after")
                    status = "Incomplete response. " + data["message"]
                    if retry:
                        status += f" Retry in {retry} seconds."
                    yield link_citations(answer), render_sources(sources), status
                    return
                elif event == "done":
                    done = True
                    timings, usage = data.get("timings", {}), data.get("usage", {})
                    status = f"Complete · {timings.get('end_to_end_seconds', 0):.2f}s · {len(data['sources'])} excerpts"
                    if usage.get("total_tokens") is not None:
                        status += f" · {usage['total_tokens']:,} tokens"
                    if data.get("citation_warnings"):
                        status += " · " + " ".join(data["citation_warnings"])
                    yield link_citations(data["answer"]), render_sources(data["sources"]), status
                    return
                yield link_citations(answer), render_sources(sources), "Reviewing evidence and drafting answer…"
        if not done:
            yield link_citations(answer), render_sources(sources), "Connection ended before the answer completed. Please retry."
    except requests.Timeout:
        yield link_citations(answer), render_sources(sources), "The request timed out. Please retry with a narrower question."
    except (requests.RequestException, ValueError, KeyError):
        yield link_citations(answer), render_sources(sources), "Unable to complete the request. Check the API connection and try again."


CSS = """
.gradio-container {max-width:1160px!important; margin:auto!important; font-family:Inter,Arial,sans-serif!important}
.brand {padding:32px 0 16px; border-bottom:1px solid #dce3ed; margin-bottom:20px}
.brand .eyebrow {color:var(--body-text-color-subdued,#426285); font-size:12px; font-weight:700; letter-spacing:2px}
.brand h1 {font-size:38px; letter-spacing:-1.5px; margin:8px 0; color:var(--body-text-color,#132b47)}
.brand p {font-size:16px; color:var(--body-text-color-subdued,#52667c); max-width:640px; line-height:1.6}
#answer {min-height:180px; line-height:1.8; padding:20px; border:1px solid #dce3ed; border-radius:12px}
#status {min-height:28px; font-size:13px; color:#52667c}
.source-list {display:grid; grid-template-columns:1fr; gap:12px}
.source-card {border:1px solid #dce3ed; border-radius:10px; padding:16px; overflow-wrap:anywhere; background:var(--background-fill-primary,#fff); color:var(--body-text-color,#213b55)}
.source-card summary {cursor:pointer; font-weight:600; font-size:13px; line-height:1.7}
.source-card p {line-height:1.7; white-space:pre-wrap; font-size:13px}
.source-tag {display:inline-block; padding:2px 7px; margin-right:5px; border-radius:5px; color:#2459a6; background:#eaf1fc}
.source-page {display:block; margin-top:5px; color:var(--body-text-color-subdued,#52667c); font-weight:400}
.source-meta,.source-card small {color:var(--body-text-color-subdued,#52667c); font-size:12px}
.source-card:target {border:2px solid #2459a6}
@media(max-width:640px) {.brand {padding-top:16px}.brand h1 {font-size:30px} #answer {padding:12px}.source-card {padding:12px}}
"""


def create_interface():
    with gr.Blocks(title="DeepClause | Contract Intelligence") as demo:
        gr.HTML('''<header class="brand"><div class="eyebrow">CONTRACT INTELLIGENCE</div>
            <h1>DeepClause</h1><p>Find the clause. Understand the obligation.<br>
            Ask a question and inspect the contract evidence behind the answer.</p></header>''')
        with gr.Row():
            with gr.Column(scale=3):
                question = gr.Textbox(label="Your question", lines=3, max_lines=6,
                    placeholder="What are the termination rights and notice requirements?")
                with gr.Accordion("Focus on a contract", open=False):
                    filename = gr.Textbox(label="Exact PDF filename (optional)",
                        placeholder="Agreement.PDF")
                button = gr.Button("Analyze contracts", variant="primary")
                status = gr.Markdown("Ready when you are.", elem_id="status")
                gr.Markdown("### Answer")
                answer = gr.Markdown("Your analysis will appear here, with citations to the excerpts.",
                                     sanitize_html=True, elem_id="answer")
            with gr.Column(scale=2, min_width=280):
                gr.Markdown("### Source evidence\nSelect an excerpt to review the exact wording and page.")
                sources = gr.HTML("<p>Source excerpts will appear after a search.</p>")
        gr.Markdown("Answers reflect retrieved excerpts. Review the cited contract text before making a legal decision.")
        for trigger in [button.click, question.submit]:
            trigger(process_query, [question, filename], [answer, sources, status],
                    concurrency_limit=1, concurrency_id="contract-query", show_progress="minimal")
    return demo


def run_gradio():
    create_interface().queue().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")), css=CSS,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"))


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_gradio()
