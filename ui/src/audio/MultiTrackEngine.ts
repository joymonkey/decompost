import { MonitorMode } from "../types";

export interface TrackMixSettings {
  muted: boolean;
  gain: number; // 0..1.5
  pan: number;  // -1..+1
}

/**
 * Sample-accurate WebAudio multi-track playback engine supporting:
 * - All active separated stems (with individual Solo/Mute/Gain/StereoPan)
 * - Original master reference
 * - Residual (Original - Sum of Stems) difference signal
 * - Zero-latency crossfaded switching between [Stems | Original | Residual]
 * - Sample-accurate loop regions
 */
export class MultiTrackEngine {
  private ctx: AudioContext | null = null;
  private buffers: Map<string, AudioBuffer> = new Map();
  private loadedVersionKey = "";
  public buffersVersion = 0;
  private bufferListeners: Set<() => void> = new Set();

  public getBuffer(stemId: string): AudioBuffer | undefined {
    return this.buffers.get(stemId);
  }

  public subscribeBuffers(fn: () => void): () => void {
    this.bufferListeners.add(fn);
    return () => {
      this.bufferListeners.delete(fn);
    };
  }

  private sources: Map<string, AudioBufferSourceNode> = new Map();
  private trackGains: Map<string, GainNode> = new Map();
  private trackPans: Map<string, StereoPannerNode> = new Map();

  private stemsBus: GainNode | null = null;
  private origBus: GainNode | null = null;
  private resBus: GainNode | null = null;

  public playing = false;
  private startCtxTime = 0;
  private startOffsetSec = 0;
  private durationSec = 0;
  private loopRange: [number, number] | null = null;
  private monitorMode: MonitorMode = "stems";

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
    return this.ctx;
  }

  public async loadProjectTracks(
    projectId: string,
    stemIds: string[],
    versionStamp: string,
    durationSec: number
  ): Promise<void> {
    const key = `${projectId}::${versionStamp}::${stemIds.join(",")}`;
    this.durationSec = durationSec;
    if (this.loadedVersionKey === key && this.buffers.size > 0) {
      return;
    }

    const wasPlaying = this.playing;
    const resumeAt = this.getCurrentTime();
    if (wasPlaying) {
      this.stop();
    }

    const ctx = this.ensureContext();
    const allIds = ["original", "residual", ...stemIds];
    const nextBuffers = new Map<string, AudioBuffer>();

    await Promise.all(
      allIds.map(async (tid) => {
        // Original audio never changes across DSP edits, reuse if same project
        if (tid === "original" && this.loadedVersionKey.startsWith(`${projectId}::`) && this.buffers.has("original")) {
          nextBuffers.set("original", this.buffers.get("original")!);
          return;
        }
        const url = `/api/projects/${encodeURIComponent(projectId)}/audio/${encodeURIComponent(tid)}?v=${encodeURIComponent(versionStamp)}`;
        const res = await fetch(url);
        if (!res.ok) return;
        const arr = await res.arrayBuffer();
        const decoded = await ctx.decodeAudioData(arr);
        nextBuffers.set(tid, decoded);
      })
    );

    this.buffers = nextBuffers;
    this.loadedVersionKey = key;
    this.buffersVersion += 1;
    for (const fn of this.bufferListeners) {
      try {
        fn();
      } catch {
        // ignore listener errors
      }
    }

    if (wasPlaying) {
      this.play(resumeAt, this.mixSnapshot, this.soloSnapshot);
    }
  }

  private mixSnapshot: Record<string, TrackMixSettings> = {};
  private soloSnapshot: string | null = null;

  public play(
    offsetSec: number,
    mix: Record<string, TrackMixSettings>,
    soloStemId: string | null
  ): void {
    if (this.buffers.size === 0) return;
    this.stop();

    const ctx = this.ensureContext();
    this.mixSnapshot = mix;
    this.soloSnapshot = soloStemId;

    this.stemsBus = ctx.createGain();
    this.origBus = ctx.createGain();
    this.resBus = ctx.createGain();

    this.stemsBus.gain.value = this.monitorMode === "stems" ? 1 : 0;
    this.origBus.gain.value = this.monitorMode === "original" ? 1 : 0;
    this.resBus.gain.value = this.monitorMode === "residual" ? 1 : 0;

    this.stemsBus.connect(ctx.destination);
    this.origBus.connect(ctx.destination);
    this.resBus.connect(ctx.destination);

    const hasLoop =
      this.loopRange !== null && this.loopRange[1] > this.loopRange[0] + 0.05;
    let clampedOffset = Math.max(0, Math.min(Math.max(0, this.durationSec - 0.05), offsetSec));
    if (hasLoop && this.loopRange) {
      if (clampedOffset < this.loopRange[0] || clampedOffset >= this.loopRange[1]) {
        clampedOffset = this.loopRange[0];
      }
    }

    const when = ctx.currentTime + 0.015;
    this.startCtxTime = when;
    this.startOffsetSec = clampedOffset;
    this.playing = true;

    for (const [tid, buf] of this.buffers.entries()) {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      if (hasLoop && this.loopRange) {
        src.loop = true;
        src.loopStart = Math.max(0, this.loopRange[0]);
        src.loopEnd = Math.min(buf.duration, this.loopRange[1]);
      }

      if (tid === "original") {
        src.connect(this.origBus);
      } else if (tid === "residual") {
        src.connect(this.resBus);
      } else {
        const g = ctx.createGain();
        const p = ctx.createStereoPanner();
        const cfg = mix[tid] || { muted: false, gain: 1.0, pan: 0.0 };
        const effGain = this.computeEffectiveGain(tid, cfg, soloStemId);
        g.gain.value = effGain;
        p.pan.value = Math.max(-1, Math.min(1, cfg.pan));
        src.connect(g).connect(p).connect(this.stemsBus);
        this.trackGains.set(tid, g);
        this.trackPans.set(tid, p);
      }

      src.start(when, Math.min(clampedOffset, Math.max(0, buf.duration - 0.01)));
      this.sources.set(tid, src);
    }
  }

  public stop(): void {
    for (const src of this.sources.values()) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // already stopped
      }
    }
    this.sources.clear();
    this.trackGains.clear();
    this.trackPans.clear();
    this.playing = false;
  }

  public updateMix(mix: Record<string, TrackMixSettings>, soloStemId: string | null): void {
    this.mixSnapshot = mix;
    this.soloSnapshot = soloStemId;
    if (!this.ctx || !this.playing) return;
    const now = this.ctx.currentTime;
    for (const [tid, gNode] of this.trackGains.entries()) {
      const cfg = mix[tid] || { muted: false, gain: 1.0, pan: 0.0 };
      gNode.gain.setTargetAtTime(this.computeEffectiveGain(tid, cfg, soloStemId), now, 0.012);
      const pNode = this.trackPans.get(tid);
      if (pNode) {
        pNode.pan.setTargetAtTime(Math.max(-1, Math.min(1, cfg.pan)), now, 0.012);
      }
    }
  }

  public setMonitorMode(mode: MonitorMode): void {
    this.monitorMode = mode;
    if (!this.ctx || !this.playing) return;
    const now = this.ctx.currentTime;
    this.stemsBus?.gain.setTargetAtTime(mode === "stems" ? 1 : 0, now, 0.012);
    this.origBus?.gain.setTargetAtTime(mode === "original" ? 1 : 0, now, 0.012);
    this.resBus?.gain.setTargetAtTime(mode === "residual" ? 1 : 0, now, 0.012);
  }

  public setLoopRange(range: [number, number] | null): void {
    this.loopRange = range;
    if (this.playing) {
      const cur = this.getCurrentTime();
      this.play(cur, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public getCurrentTime(): number {
    if (!this.playing || !this.ctx) {
      return this.startOffsetSec;
    }
    const elapsed = Math.max(0, this.ctx.currentTime - this.startCtxTime);
    if (this.loopRange && this.loopRange[1] > this.loopRange[0] + 0.05) {
      const [l0, l1] = this.loopRange;
      const dur = l1 - l0;
      return l0 + (((this.startOffsetSec - l0 + elapsed) % dur) + dur) % dur;
    }
    const pos = this.startOffsetSec + elapsed;
    if (this.durationSec > 0 && pos >= this.durationSec) {
      this.stop();
      this.startOffsetSec = 0;
      return 0;
    }
    return pos;
  }

  public setPosition(sec: number): void {
    this.startOffsetSec = Math.max(0, Math.min(this.durationSec, sec));
    if (this.playing) {
      this.play(this.startOffsetSec, this.mixSnapshot, this.soloSnapshot);
    }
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

export const audioEngine = new MultiTrackEngine();
