import * as T from 'three'

export function mountPaper(root: HTMLElement) {
  const canvas = root.querySelector('canvas')!
  const svg = root.querySelector('svg')!
  const context = canvas.getContext('webgl2', {alpha:true, antialias:true})
  if (!context || context.isContextLost()) return
  const renderer = new T.WebGLRenderer({canvas, context, alpha:true, antialias:true})
  const scene = new T.Scene()
  const camera = new T.PerspectiveCamera(2*Math.atan(.2)*180/Math.PI, 5/3, .1, 40)
  const key = new T.DirectionalLight(0xfff6e6, 2.1)
  key.position.set(-4,4,5)
  scene.add(key, new T.HemisphereLight(0xe7f1ff,0xdce4f1,1.85))
  const texture = new T.Texture()
  texture.colorSpace = T.SRGBColorSpace
  texture.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy())
  const face = new T.MeshLambertMaterial({map:texture})
  const back = new T.MeshLambertMaterial({color:0xe1e4df, side:T.BackSide})
  const edge = new T.MeshLambertMaterial({color:0xc5cbd0, side:T.DoubleSide})
  const n = 160
  const sheet = new T.PlaneGeometry(8,3,n,8)
  const rim = new T.PlaneGeometry(8,.014,n,1)
  const reverse = new T.Mesh(sheet,back)
  reverse.position.z = -.014
  scene.add(new T.Mesh(sheet,face), reverse, new T.Mesh(rim,edge))

  // Integrate unit tangents at fixed paper intervals to preserve printed distances.
  function bend(amount:number) {
    const centers = [new T.Vector3()]
    for (let i=0;i<n;i++) {
      const u = (i+.5)/n
      const angle = amount * 1.12 * Math.sin(2*Math.PI*u) * Math.sin(Math.PI*u)
      centers.push(centers[i].clone().addScaledVector(new T.Vector3(Math.cos(angle),0,Math.sin(angle)),8/n))
    }
    const center = centers[n].clone().multiplyScalar(.5)
    centers.forEach((point,i) => {
      point.sub(center)
      const tangent = new T.Vector3().subVectors(centers[Math.min(n,i+1)].clone().sub(center),point)
      if (i===n) tangent.subVectors(point,centers[i-1])
      tangent.normalize()
      const across = new T.Vector3(0,1,0).applyAxisAngle(tangent,amount*.24*Math.sin(2*Math.PI*i/n))
      for (let j=0;j<=8;j++) {
        const p = point.clone().addScaledVector(across,1.5-3*j/8)
        sheet.attributes.position.setXYZ(j*(n+1)+i,p.x,p.y,p.z)
        if (j===8) {
          rim.attributes.position.setXYZ(i,p.x,p.y,p.z)
          rim.attributes.position.setXYZ(i+n+1,p.x,p.y,p.z-.014)
        }
      }
    })
    for (const geo of [sheet,rim]) {
      geo.attributes.position.needsUpdate = true
      geo.computeVertexNormals()
      geo.computeBoundingSphere()
    }
  }

  let frame = 0, px = 0, py = 0, last = -1
  let visible = false, disposed = false
  const events = new AbortController()
  const options = {signal:events.signal, passive:true}
  function draw() {
    frame = 0
    if (!visible || document.hidden || disposed || !texture.image) return
    try {
      const box = root.getBoundingClientRect()
      const scroll = Math.min(1, Math.max(0,window.scrollY / Math.max(1,Math.min(innerHeight*.72,box.top+window.scrollY+box.height*.45))))
      const fold = 1-scroll*scroll*(3-2*scroll)
      if (!fold || !box.width) {
        root.classList.remove('paper-live')
        return
      }
      if (fold!==last) bend(fold)
      last = fold
      const ratio = Math.min(devicePixelRatio, navigator.hardwareConcurrency<=4 ? 1 : 1.5)
      const w = Math.round(box.width*ratio), h = Math.round(box.height*ratio)
      if (canvas.width!==w || canvas.height!==h) renderer.setSize(w,h,false)
      camera.position.set((1.5+px*.36)*fold,(-4+py*.36)*fold,12+fold)
      camera.lookAt(0,0,.55*fold)
      camera.rotateZ(-.105*fold)
      renderer.render(scene,camera)
      if (!renderer.info.render.calls || context!.isContextLost()) return dispose()
      root.classList.add('paper-live')
    } catch { dispose() }
  }
  function schedule() {
    if (!disposed && visible && !document.hidden && !frame) frame = requestAnimationFrame(draw)
  }
  const viewport = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    schedule()
  })
  const resize = new ResizeObserver(schedule)
  let image: HTMLImageElement
  function update() {
    const next = image = new Image()
    next.onload = () => {
      if (disposed || image!==next) return
      texture.image = next
      texture.needsUpdate = true
      schedule()
    }
    next.onerror = () => { if (next===image) dispose() }
    next.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(svg))
  }
  const changes = new MutationObserver(update)
  function dispose() {
    if (disposed) return
    disposed = true
    root.classList.remove('paper-live')
    events.abort()
    cancelAnimationFrame(frame)
    viewport.disconnect()
    resize.disconnect()
    changes.disconnect()
    for (const item of [sheet,rim,face,back,edge,texture,renderer]) item.dispose()
  }
  canvas.addEventListener('webglcontextlost',dispose,options)
  window.addEventListener('scroll',schedule,options)
  document.addEventListener('visibilitychange',schedule,options)
  root.addEventListener('pointermove',e => {
    if (e.pointerType!=='mouse') return
    const box = root.getBoundingClientRect()
    px = 2*(e.clientX-box.left)/box.width-1
    py = 1-2*(e.clientY-box.top)/box.height
    schedule()
  }, options)
  root.addEventListener('pointerleave',() => { px = py = 0; schedule() },options)
  viewport.observe(root)
  resize.observe(root)
  changes.observe(svg,{subtree:true,attributes:true})
  update()
  return dispose
}
