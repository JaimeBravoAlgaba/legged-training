import * as THREE from "three";
import URDFLoader from "urdf-loader";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {ColladaLoader} from "three/addons/loaders/ColladaLoader.js";
import {STLLoader} from "three/addons/loaders/STLLoader.js";
import {OBJLoader} from "three/addons/loaders/OBJLoader.js";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";

const viewport=document.getElementById("viewport"), status=document.getElementById("status");
const metadata=document.getElementById("metadata"), warningBox=document.getElementById("warnings");
const warningList=document.getElementById("warning-list");
const name=new URLSearchParams(location.search).get("robot");
let renderer, controls, scene, camera, grid, axes, visual, collision, generation=0, controller;
let mode="visual", center=new THREE.Vector3(), radius=1, frame=0, disposed=false;
let resources=new Set();

function state(value,text=""){
    status.dataset.state=value; status.textContent=text;
}
function warnings(items){
    warningList.replaceChildren();
    for(const item of [...new Set(items)]){
        const li=document.createElement("li");li.textContent=item;warningList.append(li);
    }
    warningBox.hidden=!warningList.children.length;
}
function render(){
    if(disposed||!renderer||frame)return;
    frame=requestAnimationFrame(()=>{frame=0;if(!disposed)renderer.render(scene,camera);});
}
function resize(){
    if(!renderer)return;
    const w=Math.max(1,viewport.clientWidth),h=Math.max(1,viewport.clientHeight);
    renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();render();
}
function release(objects){
    const geometries=new Set(),materials=new Set(),textures=new Set();
    for(const object of objects){
        if(!object)continue;
        object.traverse(node=>{
            if(node.geometry)geometries.add(node.geometry);
            for(const mat of (Array.isArray(node.material)?node.material:[node.material])){
                if(!mat)continue;materials.add(mat);
                for(const val of Object.values(mat))if(val?.isTexture)textures.add(val);
            }
        });
    }
    textures.forEach(x=>x.dispose());materials.forEach(x=>x.dispose());geometries.forEach(x=>x.dispose());
}
function clearModels(){
    if(visual)scene.remove(visual);if(collision)scene.remove(collision);
    release([visual,collision,...resources]);visual=collision=null;resources.clear();
}
function selectMode(next){
    mode=next;
    if(visual)visual.visible=next!=="collisions";
    if(collision){
        collision.visible=next!=="visual";
        collision.traverse(n=>{
            if(n.isMesh){
                n.material.transparent=next==="overlay";
                n.material.opacity=next==="overlay"?.30:1;
                n.material.depthWrite=next!=="overlay";
                n.material.needsUpdate=true;
            }
        });
    }
    document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.mode===next)));
    render();
}
function view(which){
    if(!camera)return;
    const dirs={iso:[1,-1,.65],front:[1,0,0],side:[0,1,0],top:[0,0,1],reset:[1,-1,.65]};
    const direction=new THREE.Vector3(...(dirs[which]||dirs.iso)).normalize();
    camera.up.set(0,0,1);
    // Avoid the top-view up-vector singularity.
    if(which==="top")direction.x=1e-4;
    const vFov=THREE.MathUtils.degToRad(camera.fov);
    const hFov=2*Math.atan(Math.tan(vFov/2)*camera.aspect);
    const distance=radius/Math.sin(Math.min(vFov,hFov)/2)*1.18;
    camera.position.copy(center).addScaledVector(direction.normalize(),distance);
    camera.near=Math.max(.001,radius/200);camera.far=Math.max(100,distance*20);
    controls.target.copy(center);camera.updateProjectionMatrix();controls.update();render();
}
function fit(){
    const box=new THREE.Box3();
    for(const model of [visual,collision])if(model){model.updateMatrixWorld(true);box.union(new THREE.Box3().setFromObject(model));}
    if(box.isEmpty())throw Error("La descripción no contiene geometrías renderizables");
    box.getCenter(center);radius=Math.max(.08,box.getSize(new THREE.Vector3()).length()/2);
    grid.position.z=box.min.z;grid.scale.setScalar(Math.max(.25,radius*4));
    axes.position.set(box.min.x-radius*.15,box.min.y-radius*.15,box.min.z);
    axes.scale.setScalar(radius*.65);view("iso");
}
function allowedURL(url,assetBase){
    if(url.startsWith("data:")||url.startsWith("blob:"))return url;
    if(url.startsWith("package://preview/"))url=assetBase+url.slice("package://preview/".length);
    const resolved=new URL(url,location.origin);
    const root=new URL(assetBase,location.origin);
    if(resolved.origin!==root.origin||!resolved.pathname.startsWith(root.pathname)){
        return "/robot-preview/blocked-resource";
    }
    return resolved.href;
}
function getMesh(path,manager,cache,objects){
    const key=path, extension=path.split("?")[0].split(".").pop().toLowerCase();
    if(!cache.has(key)){
        let promise;
        if(extension==="dae")promise=new ColladaLoader(manager).loadAsync(path).then(r=>r.scene);
        else if(extension==="stl")promise=new STLLoader(manager).loadAsync(path).then(g=>new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:0x9ca8b6})));
        else if(extension==="obj")promise=new OBJLoader(manager).loadAsync(path);
        else if(extension==="gltf"||extension==="glb")promise=new GLTFLoader(manager).loadAsync(path).then(r=>r.scene);
        else promise=Promise.reject(Error("Formato no soportado: "+extension));
        cache.set(key,promise.then(obj=>{objects.add(obj);return obj;}));
    }
    return cache.get(key).then(obj=>obj.clone(true));
}
async function parseModel(xml,info,cache,objects,errors){
    const manager=new THREE.LoadingManager();
    manager.setURLModifier(url=>allowedURL(url,info.asset_base));
    manager.onError=url=>errors.push("No se pudo cargar "+url.split("/").pop());
    const loader=new URDFLoader(manager);
    loader.packages={preview:info.asset_base.replace(/\/$/,"")};
    const pending=[];
    loader.loadMeshCb=(path,mgr,done)=>{
        const promise=Promise.resolve().then(()=>getMesh(path,mgr,cache,objects))
          .then(obj=>done(obj)).catch(err=>{errors.push(path.split("/").pop()+": "+err.message);done(null,err);});
        pending.push(promise);
    };
    // parse builds kinematic hierarchy synchronously; await async geometry callbacks.
    const robot=loader.parse(xml);
    await Promise.all(pending);
    for(const [joint,value] of Object.entries(info.joints))robot.setJointValue(joint,value);
    robot.updateMatrixWorld(true);
    return robot;
}
async function load(){
    const id=++generation;
    controller?.abort();controller=new AbortController();
    state("loading","Preparando descripción y meshes…");metadata.textContent="Cargando modelo…";
    warnings([]);clearModels();
    if(!name){state("error","Selecciona un robot");return;}
    const cache=new Map(),objects=new Set(),errors=[];
    let v,c;
    try{
        const response=await fetch("/robot-preview/manifest/"+encodeURIComponent(name),{signal:controller.signal,cache:"no-store"});
        const info=await response.json();
        if(!response.ok)throw Error(info.error||"No se pudo resolver el robot");
        if(id!==generation||disposed)return;
        state("loading","Cargando geometrías 3D…");
        v=await parseModel(info.visual,info,cache,objects,errors);
        c=await parseModel(info.collisions,info,cache,objects,errors);
        if(id!==generation||disposed){release([v,c,...objects]);return;}
        visual=v;collision=c;resources=objects;
        collision.traverse(n=>{
            if(n.isMesh){
                const old=n.material;
                resources.add(new THREE.Mesh(n.geometry,old));
                n.material=new THREE.MeshStandardMaterial({color:0x70a5cf,roughness:.8,side:THREE.DoubleSide});
            }
        });
        scene.add(visual,collision);fit();selectMode(mode);
        warnings([...info.warnings,...info.missing.map(x=>"Recurso ausente: "+x),...errors]);
        metadata.textContent=info.name+" · "+Object.keys(info.joints).length+" articulaciones"+(info.mass===null?"":" · "+info.mass.toFixed(2)+" kg");
        state("ready");render();
    }catch(err){
        if(id!==generation||disposed){release([v,c,...objects]);return;}
        if(visual===v||collision===c)clearModels();
        else release([v,c,...objects]);
        state("error",err.message);metadata.textContent="Modelo no disponible";
    }
}
function init(){
    renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
    renderer.setClearColor(0x111720);renderer.outputColorSpace=THREE.SRGBColorSpace;
    viewport.prepend(renderer.domElement);
    scene=new THREE.Scene();camera=new THREE.PerspectiveCamera(38,1,.001,100);camera.up.set(0,0,1);
    scene.add(new THREE.HemisphereLight(0xe3edff,0x48525d,2.0));
    const key=new THREE.DirectionalLight(0xffffff,2.4);key.position.set(3,-4,5);scene.add(key);
    const fill=new THREE.DirectionalLight(0xb9d2ff,.9);fill.position.set(-3,3,2);scene.add(fill);
    grid=new THREE.GridHelper(1,20,0x415168,0x263343);grid.rotation.x=Math.PI/2;scene.add(grid);
    axes=new THREE.AxesHelper(1);scene.add(axes);
    controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=false;controls.addEventListener("change",render);
    const observer=new ResizeObserver(resize);observer.observe(viewport);resize();
    document.querySelectorAll("[data-mode]").forEach(b=>b.addEventListener("click",()=>selectMode(b.dataset.mode)));
    document.querySelectorAll("[data-view]").forEach(b=>b.addEventListener("click",()=>view(b.dataset.view)));
    document.getElementById("reload").addEventListener("click",load);
    window.addEventListener("pagehide",()=>{
        disposed=true;++generation;controller?.abort();observer.disconnect();controls.dispose();
        cancelAnimationFrame(frame);clearModels();release([grid,axes]);renderer.dispose();renderer.forceContextLoss();
    },{once:true});
    load();
}
try{init();}catch(err){state("error","WebGL no disponible: "+err.message);}
