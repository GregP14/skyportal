import Box from "@mui/material/Box";
import Chip from "@mui/material/Chip";
import CircularProgress from "@mui/material/CircularProgress";
import Typography from "@mui/material/Typography";
import Button from "../Button";
import { useScanCandidateMutation } from "../../ducks/candidate_scan";

const ACTION_LABELS = {
  save: "Suggested: save",
  reject: "Suggested: reject",
  review: "Suggested: look closer",
} as const;

const scoreColor = (score: number) =>
  score >= 0.75 ? "success" : score < 0.35 ? "error" : "warning";

// The model only proposes: saving and rejecting stay on the buttons of the row.
const CandidateScanBadge = ({ objID }: { objID: string }) => {
  const [scan, { data, isLoading }] = useScanCandidateMutation();

  if (isLoading) {
    return (
      <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
        <CircularProgress size={16} />
        <Typography variant="caption">Scanning…</Typography>
      </Box>
    );
  }

  if (!data) {
    return (
      <Box>
        <Button
          secondary
          size="small"
          data-testid={`scan-button-${objID}`}
          onClick={() => scan(objID)}
        >
          Scan with AI
        </Button>
      </Box>
    );
  }

  return (
    <Box
      data-testid={`scan-result-${objID}`}
      sx={{ display: "flex", flexDirection: "column", gap: 0.5 }}
    >
      <Box sx={{ display: "flex", flexWrap: "wrap", gap: 0.5 }}>
        <Chip
          size="small"
          color={scoreColor(data.score)}
          label={`Score ${data.score.toFixed(2)}`}
        />
        <Chip
          size="small"
          variant="outlined"
          label={ACTION_LABELS[data.suggested_action]}
        />
        {data.defects.map((defect) => (
          <Chip
            key={defect}
            size="small"
            variant="outlined"
            label={defect.replace("_", " ")}
          />
        ))}
      </Box>
      <Typography variant="caption">{data.justification}</Typography>
      <Box>
        <Button size="small" onClick={() => scan(objID)}>
          Scan again
        </Button>
      </Box>
    </Box>
  );
};

export default CandidateScanBadge;