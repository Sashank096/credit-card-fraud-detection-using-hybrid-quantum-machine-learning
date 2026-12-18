export default function AboutPage() {
  const sections = [
    ["Problem", "Highly imbalanced credit card fraud detection requires methods that prioritize fraud recall and precision without relying on accuracy alone."],
    ["Methodology", "A stratified split, training-only scaling, class weighting, and PCA fitted only on training data support compatible experiments."],
    ["Architecture", "Next.js provides the analytics interface; FastAPI exposes dataset, training, comparison, prediction, and quantum endpoints."],
    ["Limitations", "Aer is a simulator, not quantum hardware. Full-dataset VQC training can be slow, and quantum demonstrations are not evidence of production performance."],
    ["Technologies", "FastAPI, Pydantic, Pandas, Scikit-learn, Imbalanced-learn, Qiskit, Qiskit Aer, Qiskit Machine Learning, Next.js, Recharts."],
    ["Future scope", "Add larger controlled experiments, uncertainty estimates, hardware backends, model monitoring, and explainability."],
  ];

  return (
    <div className="page">
      <h1 className="page-title">About this project</h1>
      <p className="muted">Scientific comparison of classical and variational quantum classifiers</p>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:12,marginTop:18}}>
        {sections.map(([title,text]) => (
          <section className="surface" key={title} style={{padding:20}}>
            <h2 style={{fontSize:16,margin:"0 0 8px"}}>{title}</h2>
            <p className="muted" style={{fontSize:13,lineHeight:1.7,margin:0}}>{text}</p>
          </section>
        ))}
      </div>
    </div>
  );
}
