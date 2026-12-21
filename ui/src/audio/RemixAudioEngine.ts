import { RemixSourceMode } from "../types";
import { TrackMixSettings } from "./MultiTrackEngine";

/**
 * Sample-accurate dual-bus WebAudio multi-track playback engine for Module 3.
 * Keeps finalized original stems and re-composed rendered stems playing in parallel per track
 * so dragging the Original <-> Re-Composed blend slider or toggling Compare Original crossfades
 * smoothly in real time with zero playback restart or audio glitch.
 */
export class RemixAudioEngine {
  private ctx: AudioContext | null = null;
  private originalBuffers: Map<string, AudioBuffer> = new Map();
  private recomposedBuffers: Map<string, { version: string; buffer: AudioBuffer }> = new Map();
  private previewCache: Map<string, AudioBuffer> = new Map();
  private trackBlends: Map<string, number> = new Map();

  private loadedKey = "";
  private activeSources: AudioBufferSourceNode[] = [];
  private attachedRecompVersions: Map<string, string> = new Map();
  private origBlendGains: Map<string, GainNode> = new Map();
  private recompBlendGains: Map<string, GainNode> = new Map();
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

    const attachedVer = this.attachedRecompVersions.get(stemId);
    const blend = this.trackBlends.get(stemId) ?? 0;
    if (this.playing && attachedVer !== version && blend > 0.005 && !this.compareOriginal) {
      const pos = this.getCurrentTime();
      this.play(pos, this.mixSnapshot, this.soloSnapshot);
    }
  }

  public syncTrackBlends(blends: Record<string, number>): void {
    for (const [sid, raw] of Object.entries(blends)) {
      const clamped = Math.max(0, Math.min(1, Number.isFinite(raw) ? raw : 0));
      this.trackBlends.set(sid, clamped);
    }
    this.applyBlendGainsNow();
  }

  public setTrackBlend(stemId: string, blend: number): void {
    const clamped = Math.max(0, Math.min(1, Number.isFinite(blend) ? blend : 0));
    this.trackBlends.set(stemId, clamped);
    if (this.playing) {
      if (
        clamped > 0.005 &&
        !this.compareOriginal &&
        this.recomposedBuffers.has(stemId) &&
        !this.recompBlendGains.has(stemId)
      ) {
        const pos = this.getCurrentTime();
        this.play(pos, this.mixSnapshot, this.soloSnapshot);
        return;
      }
      this.applyBlendGainsNow();
    }
  }

  public syncTrackSources(sources: Record<string, RemixSourceMode>): void {
    const blends: Record<string, number> = {};
    for (const [sid, mode] of Object.entries(sources)) {
      if (mode === "original") {
        blends[sid] = 0;
      } else {
        const cur = this.trackBlends.get(sid) ?? 0;
        blends[sid] = cur > 0.005 ? cur : 1;
      }
    }
    this.syncTrackBlends(blends);
  }

  public setTrackSource(stemId: string, mode: RemixSourceMode): void {
    if (mode === "original") {
      this.setTrackBlend(stemId, 0);
    } else {
      const cur = this.trackBlends.get(stemId) ?? 0;
      this.setTrackBlend(stemId, cur > 0.005 ? cur : 1);
    }
  }

  public setCompareOriginal(compare: boolean): void {
    if (this.compareOriginal === compare) return;
    this.compareOriginal = compare;
    this.applyBlendGainsNow();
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
      const gTrack = ctx.createGain();
      const pTrack = ctx.createStereoPanner();
      const cfg = mix[sid] || { muted: false, gain: 1.0, pan: 0.0 };
      gTrack.gain.value = this.computeEffectiveGain(sid, cfg, soloStemId);
      pTrack.pan.value = Math.max(-1, Math.min(1, cfg.pan));
      gTrack.connect(pTrack).connect(ctx.destination);
      this.trackGains.set(sid, gTrack);
      this.trackPans.set(sid, pTrack);

      const [origG, recompG] = this.computeBlendGains(sid);

      // Always run Original buffer in parallel for glitch-free crossfading
      if (clampedOffset < origBuf.duration - 0.01) {
        const origSrc = ctx.createBufferSource();
        origSrc.buffer = origBuf;
        const gOrig = ctx.createGain();
        gOrig.gain.value = origG;
        origSrc.connect(gOrig).connect(gTrack);
        origSrc.start(when, clampedOffset);
        this.activeSources.push(origSrc);
        this.origBlendGains.set(sid, gOrig);
      }

      const recompEntry = this.recomposedBuffers.get(sid);
      if (recompEntry && clampedOffset < recompEntry.buffer.duration - 0.01) {
        const recompSrc = ctx.createBufferSource();
        recompSrc.buffer = recompEntry.buffer;
        const gRecomp = ctx.createGain();
        gRecomp.gain.value = recompG;
        recompSrc.connect(gRecomp).connect(gTrack);
        recompSrc.start(when, clampedOffset);
        this.activeSources.push(recompSrc);
        this.recompBlendGains.set(sid, gRecomp);
        this.attachedRecompVersions.set(sid, recompEntry.version);
      }
    }
  }

  public stop(): void {
    for (const src of this.activeSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // already stopped
      }
    }
    this.activeSources = [];
    this.attachedRecompVersions.clear();
    this.origBlendGains.clear();
    this.recompBlendGains.clear();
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

  public clearRecomposedBuffers(): void {
    this.stop();
    this.recomposedBuffers.clear();
    for (const sid of this.trackBlends.keys()) {
      this.trackBlends.set(sid, 0);
    }
    this.startOffsetSec = 0;
    this.compareOriginal = false;
  }

  public clearCache(): void {
    this.stop();
    this.originalBuffers.clear();
    this.recomposedBuffers.clear();
    this.trackBlends.clear();
    this.loadedKey = "";
    this.startOffsetSec = 0;
    this.compareOriginal = false;
  }

  private computeBlendGains(stemId: string): [number, number] {
    if (this.compareOriginal || !this.recomposedBuffers.has(stemId)) {
      return [1.0, 0.0];
    }
    const b = Math.max(0, Math.min(1, this.trackBlends.get(stemId) ?? 0));
    if (b <= 0.005) return [1.0, 0.0];
    if (b >= 0.995) return [0.0, 1.0];
    return [Math.cos(b * Math.PI * 0.5), Math.sin(b * Math.PI * 0.5)];
  }

  private applyBlendGainsNow(): void {
    if (!this.ctx || !this.playing) return;
    const now = this.ctx.currentTime;
    for (const sid of this.originalBuffers.keys()) {
      const [origG, recompG] = this.computeBlendGains(sid);
      const oNode = this.origBlendGains.get(sid);
      if (oNode) oNode.gain.setTargetAtTime(origG, now, 0.015);
      const rNode = this.recompBlendGains.get(sid);
      if (rNode) rNode.gain.setTargetAtTime(recompG, now, 0.015);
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

export const remixAudioEngine = new RemixAudioEngine();
