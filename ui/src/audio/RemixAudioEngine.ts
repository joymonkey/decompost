import { RemixSourceMode } from "../types";
import { TrackMixSettings } from "./MultiTrackEngine";

/**
 * Sample-accurate WebAudio multi-track playback engine for Module 3 (Electronic & Chiptune Re-Composer).
 * Keeps finalized original stems and re-composed rendered stems loaded side-by-side so switching
 * between Original and Re-Composed (or toggling Compare Original Mix) is instantaneous.
 */
export class RemixAudioEngine {
  private ctx: AudioContext | null = null;
  private originalBuffers: Map<string, AudioBuffer> = new Map();
  private recomposedBuffers: Map<string, { version: string; buffer: AudioBuffer }> = new Map();
  private previewCache: Map<string, AudioBuffer> = new Map();
  private trackSources: Map<string, RemixSourceMode> = new Map();

  private loadedKey = "";
  private activeSources: Map<string, AudioBufferSourceNode> = new Map();
  private trackGains: Map<string, GainNode> = new Map();
  private trackPans: Map<string, StereoPannerNode> = new Map();
  private previewSource: AudioBufferSourceNode | null = null;

  public playing = false;
  private startCtxTime = 0;
  private startOffsetSec = 0;
  private durationSec = 0;
  private compareOriginal = false;

  private mixSnapshot: Record<string, TrackMixSettings> = {};
  private soloSnapshot: string | null = null;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
    return this.ctx;
  }

  public async loadFinalizedTracks(
    projectId: string,
    stemIds: string[],
    finalizedAt: string,
    durationSec: number
  ): Promise<void> {
    const key = `${projectId}::${finalizedAt}::${stemIds.join(",")}`;
    this.durationSec = durationSec;
    if (this.loadedKey === key && this.originalBuffers.size > 0) {
      return;
    }

    const wasPlaying = this.playing;
    const resumeAt = this.getCurrentTime();
    if (wasPlaying) {
      this.stop();
    }

    const ctx = this.ensureContext();
    const nextOrig = new Map<string, AudioBuffer>();
    await Promise.all(
      stemIds.map(async (sid) => {
        const url = `/api/projects/${encodeURIComponent(projectId)}/remix/audio/finalized/${encodeURIComponent(sid)}?v=${encodeURIComponent(finalizedAt)}`;
        const res = await fetch(url);
        if (!res.ok) return;
        const arr = await res.arrayBuffer();
        const decoded = await ctx.decodeAudioData(arr);
        nextOrig.set(sid, decoded);
      })
    );

    this.originalBuffers = nextOrig;
    this.recomposedBuffers.clear();
    this.loadedKey = key;

    if (wasPlaying) {
      this.play(resumeAt, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public async loadRenderedTrack(
    projectId: string,
    stemId: string,
    version: string
  ): Promise<void> {
    if (!version) return;
    const existing = this.recomposedBuffers.get(stemId);
    if (existing && existing.version === version) return;

    const ctx = this.ensureContext();
    const url = `/api/projects/${encodeURIComponent(projectId)}/remix/audio/rendered/${encodeURIComponent(stemId)}?v=${encodeURIComponent(version)}`;
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return;
    const arr = await res.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arr);
    this.recomposedBuffers.set(stemId, { version, buffer: decoded });

    if (this.playing && this.trackSources.get(stemId) === "recomposed" && !this.compareOriginal) {
      const pos = this.getCurrentTime();
      this.play(pos, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public syncTrackSources(sources: Record<string, RemixSourceMode>): void {
    let changed = false;
    for (const [sid, mode] of Object.entries(sources)) {
      if (this.trackSources.get(sid) !== mode) {
        this.trackSources.set(sid, mode);
        changed = true;
      }
    }
    if (changed && this.playing && !this.compareOriginal) {
      const pos = this.getCurrentTime();
      this.play(pos, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public setTrackSource(stemId: string, mode: RemixSourceMode): void {
    if (this.trackSources.get(stemId) === mode) return;
    this.trackSources.set(stemId, mode);
    if (this.playing && !this.compareOriginal) {
      const pos = this.getCurrentTime();
      this.play(pos, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public setCompareOriginal(compare: boolean): void {
    if (this.compareOriginal === compare) return;
    this.compareOriginal = compare;
    if (this.playing) {
      const pos = this.getCurrentTime();
      this.play(pos, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public play(
    offsetSec: number,
    mix: Record<string, TrackMixSettings>,
    soloStemId: string | null
  ): void {
    if (this.originalBuffers.size === 0) return;
    this.stop();

    const ctx = this.ensureContext();
    this.mixSnapshot = mix;
    this.soloSnapshot = soloStemId;

    const clampedOffset = Math.max(0, Math.min(Math.max(0, this.durationSec - 0.05), offsetSec));
    const when = ctx.currentTime + 0.015;
    this.startCtxTime = when;
    this.startOffsetSec = clampedOffset;
    this.playing = true;

    for (const [sid, origBuf] of this.originalBuffers.entries()) {
      const useRecomp =
        !this.compareOriginal &&
        this.trackSources.get(sid) === "recomposed" &&
        this.recomposedBuffers.has(sid);
      const buf = useRecomp ? this.recomposedBuffers.get(sid)!.buffer : origBuf;
      if (clampedOffset >= buf.duration - 0.01) continue;

      const src = ctx.createBufferSource();
      src.buffer = buf;

      const g = ctx.createGain();
      const p = ctx.createStereoPanner();
      const cfg = mix[sid] || { muted: false, gain: 1.0, pan: 0.0 };
      g.gain.value = this.computeEffectiveGain(sid, cfg, soloStemId);
      p.pan.value = Math.max(-1, Math.min(1, cfg.pan));

      src.connect(g).connect(p).connect(ctx.destination);
      src.start(when, clampedOffset);

      this.activeSources.set(sid, src);
      this.trackGains.set(sid, g);
      this.trackPans.set(sid, p);
    }
  }

  public stop(): void {
    for (const src of this.activeSources.values()) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // already stopped
      }
    }
    this.activeSources.clear();
    this.trackGains.clear();
    this.trackPans.clear();
    this.playing = false;
  }

  public updateMix(mix: Record<string, TrackMixSettings>, soloStemId: string | null): void {
    this.mixSnapshot = mix;
    this.soloSnapshot = soloStemId;
    if (!this.ctx || !this.playing) return;
    const now = this.ctx.currentTime;
    for (const [sid, gNode] of this.trackGains.entries()) {
      const cfg = mix[sid] || { muted: false, gain: 1.0, pan: 0.0 };
      gNode.gain.setTargetAtTime(this.computeEffectiveGain(sid, cfg, soloStemId), now, 0.012);
      const pNode = this.trackPans.get(sid);
      if (pNode) {
        pNode.pan.setTargetAtTime(Math.max(-1, Math.min(1, cfg.pan)), now, 0.012);
      }
    }
  }

  public getCurrentTime(): number {
    if (!this.playing || !this.ctx) {
      return this.startOffsetSec;
    }
    const elapsed = Math.max(0, this.ctx.currentTime - this.startCtxTime);
    const pos = this.startOffsetSec + elapsed;
    if (this.durationSec > 0 && pos >= this.durationSec) {
      this.stop();
      this.startOffsetSec = 0;
      return 0;
    }
    return pos;
  }

  public setPosition(sec: number): void {
    this.startOffsetSec = Math.max(0, Math.min(Math.max(0, this.durationSec), sec));
    if (this.playing) {
      this.play(this.startOffsetSec, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public async playOneShot(url: string, stopPrevious = false): Promise<void> {
    const ctx = this.ensureContext();
    let buf = this.previewCache.get(url);
    if (!buf) {
      const res = await fetch(url);
      if (!res.ok) return;
      const arr = await res.arrayBuffer();
      buf = await ctx.decodeAudioData(arr);
      this.previewCache.set(url, buf);
    }
    if (stopPrevious && this.previewSource) {
      try {
        this.previewSource.stop();
        this.previewSource.disconnect();
      } catch {
        // already stopped
      }
      this.previewSource = null;
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const g = ctx.createGain();
    g.gain.value = 0.9;
    src.connect(g).connect(ctx.destination);
    src.start();
    if (stopPrevious) {
      this.previewSource = src;
      src.onended = () => {
        if (this.previewSource === src) {
          this.previewSource = null;
        }
      };
    }
  }

  public clearCache(): void {
    this.stop();
    this.originalBuffers.clear();
    this.recomposedBuffers.clear();
    this.trackSources.clear();
    this.loadedKey = "";
    this.startOffsetSec = 0;
    this.compareOriginal = false;
  }

  private computeEffectiveGain(
    stemId: string,
    cfg: TrackMixSettings,
    soloStemId: string | null
  ): number {
    if (cfg.muted) return 0;
    if (soloStemId && soloStemId !== stemId) return 0;
    return cfg.gain;
  }
}

export const remixAudioEngine = new RemixAudioEngine();
