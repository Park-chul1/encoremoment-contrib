from pathlib import Path
p=Path('main.tex')
s=p.read_text(); a,b=s.split(r'\begin{abstract}'); old,b=b.split(r'\end{abstract}')
p.write_text(a+r'''\begin{abstract}
Encore Moment saves short clips of audience reactions during shared viewing. The desktop application keeps camera footage in a local rolling buffer. A reaction can therefore trigger a clip beginning 15~s before the viewer laughed, screamed, gasped, cheered, or applauded. When the team-controlled player supplies a soundtrack reference, the client can cancel its echo before analysis. V1 sends sampled images and audio to an AWS inference service. V2 runs detection on the viewer's PC. Both report reaction intensity and timing, and the viewer can review, trim, download, or delete the saved clips. Sections I--IV describe the requirements and specification baseline. Section~V describes the implemented architecture, source directories, and thirteen modules. Section~VI follows two implemented laptop workflows from session start to clip review and deletion.
\end{abstract}'''+b)
p=Path('sections/introduction.tex'); s=p.read_text(); a,_=s.split('This is Submission B,')
p.write_text(a+r'''Sections I--IV give the specification baseline from Submission~B of the course project~\cite{assignment}. Sections V and VI describe the implementation and its use cases for Submission~C/D. The repository at \url{https://github.com/SWE-encore/encoremoment} includes the paper's source in \url{documents/encore-moment-submission-cd-latex.zip}. Section~III-C describes the development process and integration responsibilities.
''')
p=Path('sections/architecture.tex'); s=p.read_text()
def swap(a,b):
 global s
 assert s.count(a)==1,repr(a)
 s=s.replace(a,b)
def line(start,replacement):
 found=[l for l in s.splitlines() if l.startswith(start)]
 assert len(found)==1,start
 swap(found[0],replacement)
swap(r'commit \code{9965cdd}, 2026-12-02',r'commit \code{f4c07c8}, 2026-12-03')
line(r'Sections I--IV are kept',r'Sections I--IV describe the Submission~B specification baseline. Table~\ref{tab:changes} summarizes the changes made during implementation.')
swap(r'V1: WebP (Q87) frames and 24~kbps Opus, about 64.7~kbps; V2: nothing leaves the PC',r'V1: WebP Q87 and 24~kbps Opus. V2: RGB and PCM16 on the PC.')
line(r'\caption{V1 architecture:',r'\caption{V1 server-assisted capture. The desktop keeps the recording and sends compressed analysis samples through a private WebSocket tunnel. The API pod dispatches scoring through Redis Streams and returns event updates. The inference worker uses the T4 for AST and ConvNeXt-Tiny. Optional RDS history stores finalized event metadata.}')
line(r'\caption{V2 architecture:',r"""\caption{V2 on-device capture. The session client exchanges RGB frames, PCM16 audio, and event updates with a local CPU service over a loopback WebSocket. The desktop stores the session log in SQLite and the clip index in JSON. Capture, analysis, and clip export all take place on the viewer's PC.}""")
line('Encore Moment implements a two-path',r'''The desktop records VP8 video and microphone audio in a local rolling buffer. A separate analysis path samples 320$\times$180 camera frames and 16~kHz mono audio. In V1, those samples leave the PC for inference. In V2, the local service reads them on the same PC. In both versions the detector returns reaction metadata, and the client uses the trigger timestamps to select footage from its buffer. Figs.~\ref{fig:arch-v1} and~\ref{fig:arch-v2} show the two paths.''')
line(r'\item \textbf{Desktop client (viewer',r"""\item \textbf{Desktop client (viewer's PC):} The PySide6 application captures enabled sensors and can cancel playback echo when the player supplies a reference. With the camera enabled, it retains 35~s of recent media. OPEN and UPDATE establish the clip interval, initially from 15~s before to 10~s after the trigger. GStreamer exports the WebM when the interval closes and footage is available. SQLite records the applied event revisions.""")
swap(r"The \textit{worker pod} scores them: AST with LoRA on the GPU for sound, YuNet with ConvNeXt-Tiny on the CPU for faces.",r"In the \textit{worker pod}, AST with LoRA scores sound on the GPU. OpenCV YuNet locates faces on the CPU and ConvNeXt-Tiny scores the face crops through ONNX Runtime's CUDA provider.")
swap(r'and \code{control\_ack} and \code{event\_update} JSON back.',r'and event updates, control acknowledgements, and live diagnostic scores back.')
swap('about 64.7~kbps in total; on a 12-second test input this was 97~KB against 4.54~MB uncompressed.','averaging 64.7~kbps of media payload on the 12-second test input (97~KB versus 4.54~MB uncompressed).')
swap('Each model runs in its own process and Python environment.','AST and the face models use worker processes. V2 loads YAMNet directly in its local inference service.')
swap('It refreshes from the state the session and devices actually hold, never from a timer.','A 100~ms Qt timer refreshes the display from the session and device states.')
swap('sends analysis samples, delivers each server event exactly once, survives connection drops, and records the session locally','sends analysis samples, resumes from the last applied cursor after reconnection, and records applied changes locally')
line(r'\item \textbf{Exactly-once delivery}',r"""\item \textbf{Replay handling} (\code{contract.py}): \code{SessionView} applies event updates in cursor order and ignores revisions already applied. It keeps the latest revision for each \code{event\_id}.""")
swap(r'\code{playback\_anchor}, \code{event\_update}, and the binary audio and camera frames.',r'\code{playback\_anchor}, \code{event\_update}, and the header of an audio chunk. The transport code packs sampled camera frames with audio in binary messages.')
swap("and checks every model file's SHA-256 before loading.","and verifies pinned model checksums before loading.")
swap('YuNet + ConvNeXt-Tiny, CPU','YuNet on CPU, ConvNeXt-Tiny on GPU')
swap(r'through ONNX Runtime; V2 feeds',r'on CUDA in the AWS worker. V2 feeds')
swap('ONNX Runtime 1.20.1 and OpenCV (YuNet, ConvNeXt)','OpenCV (YuNet) and ONNX Runtime GPU 1.22.0 (ConvNeXt)')
line(r'\item \textbf{Verification} (\code{verify.py})',r'\item \textbf{Verification}: \code{smoke.py} sends a labelled laughter clip from the API pod. \code{verify.py} checks that the FINAL event IDs returned by the server match the rows in RDS.')
p.write_text(s)
p=Path('sections/use-cases.tex'); s=p.read_text()
s=r'''\section{Use Cases}
The laptop application supports remote inference on AWS (V1) and CPU inference on the same PC (V2). Both versions use the same event and clip rules. The workflows below cover capture and review on the implemented desktop application. LG CLOiD and LG webOS smart TVs are intended deployment targets.
'''+'\n'+s[s.index(r'\subsection{Use Case 3:'):]
s=s.replace('Use Case 3','Use Case 1').replace('Use Case 4','Use Case 2')
s=s.replace('Requirements 1, 2, 3, 5, 6, 9, 10, and 11.','Requirements 2, 3, 5, 6, 9, 10, and 11.')
a=s.index(r'\item The client sends microphone audio');b=s.index(r'\item A clip from',a)
s=s[:a]+r'''\item In V1 the client sends microphone audio and sampled camera frames to the remote detector. In V2 the detector receives them locally. The illustrated session used microphone mode without a content player. Its timecode therefore counts from Start. With the team player active, the client can use its playback audio for echo cancellation before analysis (Requirement~1, a separate configuration).
\item A detected laugh opens an event. Its type, intensity, and capture time are recorded. Once the detector finalizes the event, it appears under \textbf{Tonight's highlights}, for example \emph{Laughter, high intensity, 00:35} (Fig.~\ref{fig:uc-live}, Requirements 2, 3, and 9).
'''+s[b:]
s=s.replace(r'clicks \textbf{Delete clip}.',r'clicks \textbf{Delete clip} and confirms the prompt.')
p.write_text(s)
p=Path('README.md');p.write_text('''# Encore Moment Submission C and D

This package contains the IEEE-format paper and its figures. Sections I–IV retain the project specification baseline. Section V documents the V1 server and V2 on-device architectures, directory organization, and thirteen software modules. Section VI follows two implemented laptop workflows with screenshots.

From the extracted directory, run the following command to build the paper with its references.

    latexmk -pdf main.tex

For Overleaf, select main.tex as the main document.
''')
p=Path('main.tex')
p.write_text(p.read_text().replace(r'\IEEEtriggeratref{11}'+'\n',''))
