import { Plus, Trash2, ShieldCheck } from "lucide-react";
export type LayerOptions = { activation: string; weight: string; bias: string; biasValue: number };
export type HiddenOptions = LayerOptions & { size: number };
export type Studio = {
  layers: HiddenOptions[]; output: LayerOptions; loss: string; schedule: string;
  stepSize: number; factor: number; decay: number; power: number; workers: number;
  checkpoint: number; shuffle: boolean; dataSeed: number;
};
const defaults = { weight: "xavier_uniform", bias: "zero", biasValue: 0.01 };
export const initialStudio: Studio = {
  layers: [{ size: 8, activation: "relu", ...defaults }, { size: 4, activation: "relu", ...defaults }],
  output: { activation: "softmax", ...defaults }, loss: "cross_entropy", schedule: "constant",
  stepSize: 10, factor: 0.5, decay: 0.01, power: 2, workers: 1, checkpoint: 1, shuffle: false, dataSeed: 42,
};
const weights = [["he_uniform","He uniform"],["he_normal","He normal"],["xavier_uniform","Xavier uniform"],["xavier_normal","Xavier normal"],["random_uniform","Random uniform"],["random_normal","Random normal"]];
const biases = [["zero","Zero"],["small","Small constant (0.01)"],["constant","Custom constant"]];
const hiddenActs = [["relu","ReLU"],["leaky_relu","Leaky ReLU (0.01)"],["sigmoid","Sigmoid"],["linear","Linear"]];
const outputActs = [["softmax","Softmax"],["sigmoid","Sigmoid"],["linear","Linear"]];
function Choice({label,value,options,onChange}:{label:string;value:string;options:string[][];onChange:(v:string)=>void}){
  return <label>{label}<select value={value} onChange={e=>onChange(e.target.value)}>{options.map(([v,l])=><option key={v} value={v}>{l}</option>)}</select></label>;
}
function NumberField({label,value,onChange,min,max,step=1}:{label:string;value:number;onChange:(v:number)=>void;min:number;max:number;step?:number|"any"}){
  return <label>{label}<input type="number" required min={min} max={max} step={step} value={value} onChange={e=>onChange(e.target.valueAsNumber)}/></label>;
}
function Initializers({layer,change}:{layer:LayerOptions;change:(p:Partial<LayerOptions>)=>void}){
  return <><div className="studio-grid"><Choice label="Weight initialization" value={layer.weight} options={weights} onChange={weight=>change({weight})}/><Choice label="Bias initialization" value={layer.bias} options={biases} onChange={bias=>change({bias})}/></div>{layer.bias==="constant"&&<NumberField label="Bias value" value={layer.biasValue} onChange={biasValue=>change({biasValue})} min={-100} max={100} step="any"/>}</>;
}
export default function KaggleStudio({value,change,epochs,batch,rate,setEpochs,setBatch,setRate}:{value:Studio;change:(s:Studio)=>void;epochs:number;batch:number;rate:number;setEpochs:(n:number)=>void;setBatch:(n:number)=>void;setRate:(n:number)=>void}){
  const patch=(p:Partial<Studio>)=>change({...value,...p});
  const update=(i:number,p:Partial<HiddenOptions>)=>patch({layers:value.layers.map((l,j)=>j===i?{...l,...p}:l)});
  return <div className="training-studio stack">
    <div className="studio-intro"><div><small className="studio-kicker">NEURALCORE / KAGGLE</small><h3>Training Studio</h3><p>Design each layer, choose the training mathematics and run on the Java engine.</p></div><span className="studio-engine"><ShieldCheck size={14}/> Java</span></div>
    <section className="studio-section stack"><div className="studio-heading"><h4>01 · Network architecture</h4><small>{value.layers.length} hidden layers</small></div>
    {value.layers.map((l,i)=><div className="studio-layer stack" key={i}><div className="studio-heading"><strong>Hidden layer {i+1}</strong><button type="button" aria-label={"Remove hidden layer "+(i+1)} onClick={()=>patch({layers:value.layers.filter((_,j)=>j!==i)})}><Trash2 size={14}/></button></div><div className="studio-grid"><NumberField label="Neurons" value={l.size} min={1} max={2048} onChange={size=>update(i,{size})}/><Choice label="Activation" value={l.activation} options={hiddenActs} onChange={activation=>update(i,{activation})}/></div><Initializers layer={l} change={p=>update(i,p)}/></div>)}
    <button type="button" className="studio-add" disabled={value.layers.length>=32} onClick={()=>patch({layers:[...value.layers,{size:32,activation:"relu",...defaults}]})}><Plus size={15}/> Add hidden layer</button>
    <div className="studio-layer stack"><div className="studio-heading"><strong>Output layer</strong><small>Width inferred from classes</small></div><Choice label="Output activation" value={value.output.activation} options={outputActs} onChange={activation=>patch({output:{...value.output,activation},loss:activation==="softmax"?"cross_entropy":activation==="linear"?"mse":value.loss==="cross_entropy"?"binary_cross_entropy":value.loss})}/><Initializers layer={value.output} change={p=>patch({output:{...value.output,...p}})}/></div></section>
    <section className="studio-section stack"><h4>02 · Training mathematics</h4><div className="studio-grid"><Choice label="Loss function" value={value.loss} options={value.output.activation==="softmax"?[["cross_entropy","Cross entropy"]]:value.output.activation==="linear"?[["mse","Mean squared error"]]:[["mse","Mean squared error"],["binary_cross_entropy","Binary cross entropy"]]} onChange={loss=>patch({loss})}/><Choice label="Learning rate schedule" value={value.schedule} options={[["constant","Constant"],["step","Step decay"],["exponential","Exponential decay"],["polynomial","Polynomial decay"]]} onChange={schedule=>patch({schedule})}/></div>
    {value.schedule==="step"&&<div className="studio-grid"><NumberField label="Step size (epochs)" value={value.stepSize} onChange={stepSize=>patch({stepSize})} min={1} max={1000}/><NumberField label="Decay factor" value={value.factor} onChange={factor=>patch({factor})} min={0.000001} max={1} step="any"/></div>}
    {value.schedule==="exponential"&&<NumberField label="Decay rate" value={value.decay} onChange={decay=>patch({decay})} min={0} max={1} step="any"/>}
    {value.schedule==="polynomial"&&<NumberField label="Polynomial power" value={value.power} onChange={power=>patch({power})} min={0.000001} max={10} step="any"/>}
    <div className="studio-grid three"><NumberField label="Epochs" value={epochs} onChange={setEpochs} min={1} max={1000}/><NumberField label="Batch size" value={batch} onChange={setBatch} min={1} max={4096}/><NumberField label="Learning rate" value={rate} onChange={setRate} min={0.00000001} max={1} step="any"/></div></section>
    <section className="studio-section stack"><h4>03 · Execution & recording</h4><div className="studio-grid"><NumberField label="CPU workers" value={value.workers} onChange={workers=>patch({workers})} min={1} max={32}/><NumberField label="Checkpoint every N epochs" value={value.checkpoint} onChange={checkpoint=>patch({checkpoint})} min={1} max={1000}/></div><label className="studio-check"><input type="checkbox" checked={value.shuffle} onChange={e=>patch({shuffle:e.target.checked})}/> Shuffle rows before training</label>{value.shuffle&&<NumberField label="Data shuffle seed (not weight seed)" value={value.dataSeed} onChange={dataSeed=>patch({dataSeed})} min={0} max={2147483647}/>}<small>CPU workers are capped by batch size and data size. The initial and final checkpoints are always recorded. Weight initialization is not seeded by the current engine.</small></section>
    <section className="studio-proof"><ShieldCheck size={18}/><div><strong>Verifiable Java execution</strong><p>The private offline notebook compiles the bundled NeuralCore Java source, runs Save.KaggleTrain, and includes source SHA-256, runtime and selected configuration in the recording. Open the Kaggle notebook to inspect its logs.</p></div></section>
  </div>;
}
