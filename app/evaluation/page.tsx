import report from "../../reports/v0.4/evaluation.json";
import EvaluationDashboard from "./EvaluationDashboard";

export default function EvaluationPage() {
  return <EvaluationDashboard report={report} />;
}
