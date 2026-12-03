"""Teknodoz Verify: AI-generated video detection demo (Gradio / Hugging Face Spaces).

Paste a video link (or upload a file) and get an authenticity score from the
ReStraV detector. A link can also be passed as `?url=...`, which pre-fills the
form and starts the check right away; the GitHub Pages site uses that to embed
this app.
"""

from __future__ import annotations

import html
import logging
import os
from urllib.parse import quote

import gradio as gr

from verify.detector import ModelUnavailable, Verdict, get_detector
from verify.downloader import DownloadFailed, download_video, purge_stale
from verify.url_guard import UrlRejected

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("teknodoz-verify")

SHARE_BASE_URL = os.getenv(
    "TEKNODOZ_SHARE_BASE_URL", "https://izmgamestudios.github.io/teknodoz-verify/"
)

VERDICT_COPY = {
    "REAL": ("Gerçek görünüyor", "Bu video, gerçek kamera çekimlerine özgü hareket düzenini gösteriyor.", "#16a34a"),
    "AI": ("Yapay zekâ üretimi olabilir", "Kareler arası hareket, AI video modellerine özgü 'kıvrımlı' bir iz çiziyor.", "#dc2626"),
    "UNCERTAIN": ("Kararsız", "Sinyal eşiğe çok yakın. Başka bir bölümü ya da daha net bir kaynağı deneyin.", "#d97706"),
}

CSS = """
.tdz-header {text-align:center; padding: 8px 0 0;}
.tdz-header h1 {font-size: 2rem; margin: 0;}
.tdz-header p {opacity: .75; margin: 4px 0 0;}
.tdz-card {border-radius: 16px; padding: 20px; border: 2px solid var(--tdz-color);}
.tdz-score {font-size: 3rem; font-weight: 800; color: var(--tdz-color); line-height: 1;}
.tdz-bar {height: 10px; border-radius: 6px; background: #e5e7eb; overflow: hidden; margin: 12px 0;}
.tdz-bar > div {height: 100%; background: var(--tdz-color);}
.tdz-muted {opacity: .7; font-size: .85rem;}
"""


def render_verdict(verdict: Verdict, source_url: str | None) -> str:
    title, body, color = VERDICT_COPY[verdict.label]
    share = ""
    if source_url:
        share_link = f"{SHARE_BASE_URL}?url={quote(source_url, safe='')}"
        share = (
            f'<p class="tdz-muted">Paylaşılabilir doğrulama linki: '
            f'<a href="{html.escape(share_link, quote=True)}" target="_blank" rel="noopener">'
            f"{html.escape(share_link)}</a></p>"
        )
    return f"""
<div class="tdz-card" style="--tdz-color:{color}">
  <div class="tdz-muted">Gerçeklik skoru</div>
  <div class="tdz-score">{verdict.authenticity_score}<span style="font-size:1.2rem">/100</span></div>
  <div class="tdz-bar"><div style="width:{verdict.authenticity_score}%"></div></div>
  <h3 style="margin:8px 0 4px">{html.escape(title)}</h3>
  <p style="margin:0 0 8px">{html.escape(body)}</p>
  <p class="tdz-muted">P(gerçek) = {verdict.prob_real:.3f} · karar eşiği τ = {verdict.tau:.2f}</p>
  {share}
</div>
"""


def render_message(text: str, color: str = "#6b7280") -> str:
    return f'<div class="tdz-card" style="--tdz-color:{color}"><p style="margin:0">{html.escape(text)}</p></div>'


def _run(video_path: str, source_url: str | None) -> str:
    try:
        verdict = get_detector().predict(video_path)
    except ModelUnavailable as exc:
        return render_message(str(exc), "#d97706")
    except Exception:
        log.exception("Inference failed")
        return render_message("Video analiz edilemedi. Dosya bozuk ya da desteklenmeyen bir formatta olabilir.", "#dc2626")
    return render_verdict(verdict, source_url)


def verify_url(url: str):
    url = (url or "").strip()
    if not url:
        return None, render_message("Doğrulamak için bir video linki yapıştırın.")
    purge_stale()
    try:
        path = download_video(url)
    except (UrlRejected, DownloadFailed) as exc:
        return None, render_message(str(exc), "#dc2626")
    except Exception:
        log.exception("Unexpected download error")
        return None, render_message("Beklenmeyen bir hata oluştu, tekrar deneyin.", "#dc2626")

    result = _run(str(path), url)
    return str(path), result


def verify_upload(video_path: str | None):
    if not video_path:
        return render_message("Bir video dosyası yükleyin.")
    return _run(video_path, None)


def read_query_url(request: gr.Request) -> str:
    if request is None:
        return ""
    return (request.query_params.get("url") or "").strip()[:2048]


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Teknodoz Verify: AI Video Kontrol", delete_cache=(3600, 3600)) as demo:
        gr.HTML(
            '<div class="tdz-header"><h1>Teknodoz Verify</h1>'
            "<p>AI içerik kontrolü · Video gerçek mi, yapay zekâ mı?</p></div>"
        )

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tab("Link ile doğrula"):
                    url_box = gr.Textbox(
                        label="Video linki",
                        placeholder="https://www.youtube.com/watch?v=...  ·  TikTok · Instagram · X · Vimeo",
                        max_lines=1,
                    )
                    url_btn = gr.Button("Doğrula", variant="primary")
                with gr.Tab("Dosya yükle"):
                    upload = gr.Video(label="Video dosyası", sources=["upload"])
                    upload_btn = gr.Button("Doğrula", variant="primary")
                preview = gr.Video(label="İncelenen video", interactive=False)
            with gr.Column(scale=2):
                result = gr.HTML(render_message("Sonuç burada görünecek."))
                gr.Markdown(
                    "**Nasıl çalışır?** Videodan ~2 saniyelik 24 kare alınır, DINOv2 ile kodlanır. "
                    "Gerçek videolar bu temsil uzayında daha *düz* bir yol çizer; AI videoların "
                    "yolu daha kıvrımlıdır. Bu geometri küçük bir sınıflandırıcıya verilir.\n\n"
                    "<span class='tdz-muted'>Sonuç olasılıksal bir tahmindir, kesin hüküm değildir. "
                    "Yöntem: [ReStraV (NeurIPS 2025)](https://github.com/ChristianInterno/ReStraV), Apache-2.0.</span>"
                )

        url_box.submit(verify_url, inputs=url_box, outputs=[preview, result])
        url_btn.click(verify_url, inputs=url_box, outputs=[preview, result])
        upload_btn.click(verify_upload, inputs=upload, outputs=result)

        demo.load(read_query_url, inputs=None, outputs=url_box).then(
            lambda u: verify_url(u) if u else (gr.skip(), gr.skip()),
            inputs=url_box,
            outputs=[preview, result],
        )

    demo.queue(default_concurrency_limit=1, max_size=20)
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(css=CSS, theme=gr.themes.Soft())
