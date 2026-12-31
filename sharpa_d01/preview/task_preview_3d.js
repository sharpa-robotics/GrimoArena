// Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

// Each draw has geometry in link space L. Both the visible and picking passes use the same
// measured T_W_L = (position, xyzw) and orthographic camera in simulation world space W.
class D01RobotView {
  constructor(canvas, onPick, onHover, onStatus) {
    this.canvas = canvas;
    this.onPick = onPick;
    this.onHover = onHover;
    this.onStatus = onStatus;
    this.pointers = new Map();
    this.active = {};
    this.frame = 0;
    this.events();
    new ResizeObserver(() => this.invalidate()).observe(canvas);
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      this.gl = null;
      this.status("unavailable");
    });
    canvas.addEventListener("webglcontextrestored", () => this.load());
    this.load();
  }

  status(code) {
    if (this.code !== code) {
      this.code = code;
      this.onStatus(code);
    }
  }

  async load() {
    this.status("loading");
    try {
      const gl = this.canvas.getContext("webgl2", {alpha:true, antialias:true, powerPreference:"low-power"});
      if (!gl) { this.status("unavailable"); return; }
      const response = await fetch("/api/robot/mesh");
      if (!response.ok) throw new Error("Mesh HTTP " + response.status);
      const data = await response.arrayBuffer();
      const size = new DataView(data).getUint32(0, true);
      const header = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, size)));
      const vertices = new Float32Array(data, 4 + size, header.vertices * 6);
      const faces = new Uint32Array(data, 4 + size + vertices.byteLength);
      this.prepare(gl, vertices, faces);
      this.links = [...new Set(header.draws.map(draw => draw.link))];
      this.draws = header.draws.map(draw => ({...draw, id: this.links.indexOf(draw.link) + 1}));
      this.gl = gl;
      this.status("waiting");
      this.invalidate();
    } catch (error) {
      console.error("D01 3D", error);
      this.status("error");
    }
  }

  prepare(gl, vertices, faces) {
    const program = gl.createProgram();
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    };
    compile(gl.VERTEX_SHADER, `#version 300 es
      layout(location=0) in vec3 pointL;
      layout(location=1) in vec3 normal_L;
      uniform vec3 originW, centerW;
      uniform vec4 quatWL;
      uniform mat3 view;
      uniform vec2 scale, pan;
      out vec3 normal;
      vec3 rotateWL(vec3 v) {
        return v + 2.0 * cross(quatWL.xyz, cross(quatWL.xyz, v) + quatWL.w * v);
      }
      void main() {
        vec3 p = view * (rotateWL(pointL) + originW - centerW);
        gl_Position = vec4(p.xy * scale + pan, -p.z / 8.0, 1.0);
        normal = view * rotateWL(normal_L);
      }`);
    compile(gl.FRAGMENT_SHADER, `#version 300 es
      precision highp float;
      in vec3 normal;
      uniform vec3 color;
      uniform float highlight, pick;
      out vec4 frag;
      void main() {
        if (pick > 0.0) { frag = vec4(pick / 255.0, 0.0, 0.0, 1.0); return; }
        vec3 n = normalize(normal + vec3(0.0, 0.0, 0.00001));
        if (n.z < 0.0) n = -n;
        float key = max(0.0, dot(n, normalize(vec3(-.55, .78, .62))));
        float fill = max(0.0, dot(n, normalize(vec3(.65, .16, .42))));
        float gloss = pow(max(0.0, dot(n, normalize(vec3(-.43,.55,1.0)))), 32.0);
        float rim = pow(1.0 - n.z, 3.0);
        vec3 base = color * (vec3(.19,.21,.27) + .88 * key + vec3(.21,.26,.36) * fill);
        base += vec3(.16 * gloss) + vec3(.16,.24,.42) * rim;
        vec3 lit = mix(base, vec3(.06,.35,.99) * (.55 + .68 * key + .48 * rim), highlight);
        frag = vec4(pow(max(lit, vec3(0.0)), vec3(1.0/2.2)), 1.0);
      }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.u = {};
    for (const key of ["originW","centerW","quatWL","view","scale","pan","color","pick","highlight"]) {
      this.u[key] = gl.getUniformLocation(program, key);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    for (let i = 0; i < 2; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, 12*i);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.DITHER);
    // A single non-multisampled pixel avoids blended IDs at finger and shell boundaries.
    this.hitBuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.hitBuffer);
    for (const [format, attachment] of [[gl.RGBA8, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT16, gl.DEPTH_ATTACHMENT]]) {
      const buffer = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, buffer);
      gl.renderbufferStorage(gl.RENDERBUFFER, format, 1, 1);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, attachment, gl.RENDERBUFFER, buffer);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  sync(snapshot, revision) {
    const poses = snapshot?.link_poses_w;
    if (!poses) {
      if (this.latest) {
        this.latest = this.previous = this.shown = null;
        this.hover = null;
        this.onHover(null);
        this.invalidate();
      }
      return;
    }
    const scene = revision + "/" + snapshot.preview?.episode;
    if (this.latest && scene === this.scene && this.step === snapshot.step) return;
    const fresh = !this.latest || scene !== this.scene;
    this.scene = scene;
    this.step = snapshot.step;
    this.previous = fresh ? null : this.shown;
    this.latest = poses;
    this.started = performance.now();
    if (fresh) this.resetView();
    this.invalidate();
  }

  resetView() {
    const root = this.latest?.north;
    const head = this.latest?.neck_link_3;
    if (!root || !head) return;
    const [x,y,z,qx,qy,qz,qw] = root;
    const facing = Math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz));
    this.yaw = facing - .72;
    this.pitch = .17;
    this.center = [x + .15*Math.cos(facing), y + .15*Math.sin(facing), (z+head[2])*.5+.07];
    this.pan = [0, 0];
    this.zoom = 1;
    this.invalidate();
  }

  select(group, joint) {
    this.active = {group,joint};
    this.invalidate();
  }

  invalidate() {
    if (!this.frame) this.frame = requestAnimationFrame(now => this.render(now));
  }

  render(now) {
    this.frame = 0;
    const gl = this.gl;
    if (!gl) return;
    if (!this.latest || !this.center) {
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      this.status("waiting");
      return;
    }
    if (!this.latest.north || !this.latest.neck_link_3) { this.status("mismatch"); return; }
    const ratio = Math.min(2, devicePixelRatio || 1);
    const w = Math.round(this.canvas.clientWidth * ratio), h = Math.round(this.canvas.clientHeight * ratio);
    if (!w || !h) return;
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    // Interpolate only between received samples. Never extrapolate toward a commanded target.
    const t = this.previous ? Math.min(1, Math.max(0, now - this.started) / 42) : 1;
    this.shown = t === 1 ? this.latest : {};
    if (t < 1) {
      for (const link of this.links) {
        const a = this.previous[link], b = this.latest[link];
        if (!a || !b) continue;
        const sign = a[3]*b[3]+a[4]*b[4]+a[5]*b[5]+a[6]*b[6] < 0 ? -1 : 1;
        const p = a.map((value,i) => value*(1-t) + b[i]*t*(i < 3 ? 1 : sign));
        const length = Math.hypot(p[3],p[4],p[5],p[6]);
        for (let i=3; i<7; i++) p[i] /= length;
        this.shown[link] = p;
      }
      this.invalidate();
    }
    const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw), sp = Math.sin(this.pitch), cp = Math.cos(this.pitch);
    const u = this.u;
    gl.uniformMatrix3fv(u.view, false, [-sy,-cy*sp,cy*cp, cy,-sy*sp,sy*cp, 0,cp,sp]);
    gl.uniform3fv(u.centerW, this.center);
    const scale = this.zoom * 2 / 1.8;
    gl.uniform2f(u.scale, scale*h/w, scale);
    gl.uniform2fv(u.pan, this.pan);
    if (!this.latest.north || this.links.some(link => !this.latest[link])) {
      this.status("mismatch");
      return;
    }
    this.status("live");
    if (this.hoverAt) {
      this.hover = this.pick(...this.hoverAt);
      this.hoverAt = null;
      this.onHover(this.hover);
    }
    this.draw(false);
  }

  draw(picking) {
    const gl = this.gl, u = this.u;
    if (!picking) gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    let lastLink = null;
    for (const part of this.draws) {
      const pose = this.shown[part.link];
      if (!pose) continue;
      if (lastLink !== part.link) {
        gl.uniform3f(u.originW, pose[0], pose[1], pose[2]);
        gl.uniform4f(u.quatWL, pose[3], pose[4], pose[5], pose[6]);
        lastLink = part.link;
      }
      gl.uniform1f(u.pick, picking ? part.id : 0);
      if (!picking) {
        gl.uniform3fv(u.color, part.color);
        const highlight = this.hover?.link === part.link ? .62 :
          this.active.joint && part.joint === this.active.joint ? .55 : 0;
        gl.uniform1f(u.highlight, highlight);
      }
      gl.drawElements(gl.TRIANGLES, part.count, gl.UNSIGNED_INT, part.start * 4);
    }
  }

  pick(x, y) {
    if (!this.shown || !this.gl) return null;
    const gl = this.gl, pixel = new Uint8Array(4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.hitBuffer);
    gl.viewport(-Math.floor(x*this.canvas.width), -Math.floor((1-y)*this.canvas.height), this.canvas.width, this.canvas.height);
    this.draw(true);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return this.draws.find(draw => draw.id === pixel[0]) || null;
  }

  zoomAt(factor, x=.5, y=.5) {
    if (!this.center) return;
    const zoom = Math.min(18, Math.max(.45, this.zoom * factor));
    const ratio = zoom/this.zoom;
    this.pan[0] = this.pan[0]*ratio + (2*x-1)*(1-ratio);
    this.pan[1] = this.pan[1]*ratio + (1-2*y)*(1-ratio);
    this.zoom = zoom;
    this.invalidate();
  }

  events() {
    const canvas = this.canvas;
    const position = e => {
      const box = canvas.getBoundingClientRect();
      return [(e.clientX-box.left)/box.width, (e.clientY-box.top)/box.height];
    };
    const distance = () => {
      const [a,b] = this.pointers.values();
      return Math.hypot(a.x-b.x, a.y-b.y);
    };
    const clearHover = () => {
      this.hoverAt = this.hover = null;
      this.onHover(null);
      this.invalidate();
    };
    canvas.oncontextmenu = e => e.preventDefault();
    canvas.onwheel = e => {
      e.preventDefault();
      clearHover();
      this.zoomAt(Math.exp(-.0015 * e.deltaY * (e.deltaMode === 1 ? 16 : 1)), ...position(e));
    };
    canvas.onpointerleave = clearHover;
    canvas.onpointerdown = e => {
      if (!this.shown) return;
      canvas.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, {x:e.clientX, y:e.clientY});
      if (this.pointers.size === 1) {
        this.start = {x:e.clientX,y:e.clientY};
        this.moved = false;
        this.panning = e.button !== 0 || e.shiftKey;
      } else this.moved = true;
      clearHover();
    };
    canvas.onpointermove = e => {
      const from = this.pointers.get(e.pointerId);
      if (!from) {
        if (!this.pointers.size && e.pointerType === "mouse") {
          this.hoverAt = position(e);
          this.invalidate();
        }
        return;
      }
      const dx = e.clientX-from.x, dy = e.clientY-from.y;
      const pinch = this.pointers.size === 2;
      const before = pinch ? distance() : 0;
      this.pointers.set(e.pointerId, {x:e.clientX, y:e.clientY});
      if (Math.hypot(e.clientX-this.start.x, e.clientY-this.start.y) > 4) this.moved = true;
      if (!this.moved) return;
      if (pinch && before) {
        const [a,b] = this.pointers.values();
        this.zoomAt(distance()/before, ...position({clientX:(a.x+b.x)/2,clientY:(a.y+b.y)/2}));
      } else if (this.panning) {
        this.pan[0] += 2*dx/canvas.clientWidth;
        this.pan[1] -= 2*dy/canvas.clientHeight;
      } else {
        this.yaw -= dx*.012;
        this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch+dy*.012));
      }
      this.invalidate();
    };
    canvas.onpointerup = e => {
      if (!this.pointers.delete(e.pointerId)) return;
      if (!this.moved && !this.panning) {
        const part = this.pick(...position(e));
        if (part) this.onPick(part);
      }
      this.invalidate();
    };
    canvas.onlostpointercapture = canvas.onpointercancel = e => this.pointers.delete(e.pointerId);
  }
}
