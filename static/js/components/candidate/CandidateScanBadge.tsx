import { useState } from "react";
import Box from "@mui/material/Box";
import Chip from "@mui/material/Chip";
import CircularProgress from "@mui/material/CircularProgress";
import Typography from "@mui/material/Typography";
import Button from "../Button";
import {
  type RecommendedTag,
  useScanCandidateMutation,
} from "../../ducks/candidate_scan";

const ACTION_LABELS = {
  save: "Suggested: save",
  reject: "Suggested: reject",
  review: "Suggested: look closer",
} as const;

const TAG_COLORS: Record<RecommendedTag, "success" | "warning" | "error"> = {
  Icare: "success",
  keepaneye: "warning",
  notIcare: "error",
};

const scoreColor = (score: number) =>
  score >= 0.75 ? "success" : score < 0.35 ? "error" : "warning";

// The model only proposes a tag, phenomenon, and rationale: saving and rejecting stay manual.
const CandidateScanBadge = ({ objID }: { objID: string }) => {
  const [scan, { data, isLoading }] = useScanCandidateMutation();
  const [copied, setCopied] = useState(false);

  if (isLoading) {
    return (
      <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
        <CircularProgress size={16} />
        <Typography variant="caption">Scanning (photometry + context + cutouts)…</Typography>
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

  const tag = data.recommended_tag;
  const phenomenon = data.likely_phenomenon;
  const evidence = data.key_evidence ?? [];
  const scannerComment = data.scanner_comment;

  const handleCopyComment = () => {
    if (!scannerComment || !navigator.clipboard) {
      return;
    }
    navigator.clipboard.writeText(scannerComment).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    });
  };

  return (
    <Box
      data-testid={`scan-result-${objID}`}
      sx={{ display: "flex", flexDirection: "column", gap: 0.5, maxWidth: 460 }}
    >
      <Box sx={{ display: "flex", flexWrap: "wrap", gap: 0.5, alignItems: "center" }}>
        {tag ? (
          <Chip
            size="small"
            color={TAG_COLORS[tag]}
            label={`Tag: ${tag}`}
            sx={{ fontWeight: 700 }}
          />
        ) : (
          <Chip
            size="small"
            color={scoreColor(data.score)}
            label={`Score ${data.score.toFixed(2)}`}
          />
        )}
        {phenomenon && (
          <Chip
            size="small"
            variant="outlined"
            color={tag ? TAG_COLORS[tag] : "default"}
            label={
              data.confidence ? `${phenomenon} (${data.confidence})` : phenomenon
            }
          />
        )}
        {!tag && (
          <Chip
            size="small"
            variant="outlined"
            label={ACTION_LABELS[data.suggested_action]}
          />
        )}
        {data.defects.map((defect) => (
          <Chip
            key={defect}
            size="small"
            variant="outlined"
            color="warning"
            label={defect.replace("_", " ")}
          />
        ))}
      </Box>

      <Typography variant="caption">{data.justification}</Typography>

      {evidence.length > 0 && (
        <Box component="ul" sx={{ m: 0, pl: 2 }}>
          {evidence.map((item, idx) => (
            <Typography key={idx} component="li" variant="caption" color="text.secondary">
              {item}
            </Typography>
          ))}
        </Box>
      )}

      <Box sx={{ display: "flex", flexWrap: "wrap", gap: 0.5, mt: 0.25 }}>
        <Button size="small" onClick={() => scan(objID)}>
          Scan again
        </Button>
        {scannerComment && (
          <Button secondary size="small" onClick={handleCopyComment}>
            {copied ? "Copied!" : "Copy comment"}
          </Button>
        )}
      </Box>
    </Box>
  );
};

export default CandidateScanBadge;
