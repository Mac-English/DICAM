import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured. Add it in Settings > Secrets to enable AI angiography analysis.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

interface IncomingFrame {
  label: string;
  mimeType: string;
  dataBase64: string;
}

interface AnalyzeRequestBody {
  mode?: 'cine_flow' | 'current_frame' | 'all_frames' | 'full_report';
  frames?: IncomingFrame[];
  metadata?: {
    patientName?: string;
    patientId?: string;
    patientSex?: string;
    studyDescription?: string;
    seriesNumber?: number;
    seriesDescription?: string;
    modality?: string;
    cArmAngle?: string;
    coronaryTerritory?: string;
    fps?: number;
    numFrames?: number;
    isStentBoost?: boolean;
    pixelSpacingMm?: string;
    runsSummary?: string;
    qcaFindingsSummary?: string;
  };
}

const ANALYSIS_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    overallStatus: {
      type: Type.STRING,
      description:
        'One of: Normal, Suspicious, Abnormal, Stent Present, Inconclusive',
    },
    headline: {
      type: Type.STRING,
      description:
        'Concise 1-sentence clinical visual summary of what is happening in the X-ray / angiography run.',
    },
    bloodFlowAssessment: {
      type: Type.OBJECT,
      properties: {
        timiFlowGrade: {
          type: Type.STRING,
          description:
            'Estimated contrast perfusion / TIMI flow visual grade (e.g. TIMI 3 Brisk Flow, TIMI 2 Delayed Flow, TIMI 0-1 Reduced/Absent Flow, or N/A for static non-contrast images).',
        },
        flowSummary: {
          type: Type.STRING,
          description:
            'Detailed observation of contrast dye entry, vessel opacification, flow continuity, distal runoff, or washout delay.',
        },
        flowVectors: {
          type: Type.ARRAY,
          description:
            'Directional blood flow arrows traced along visible opacified vessels in normalized 0-1000 image coordinates.',
          items: {
            type: Type.OBJECT,
            properties: {
              fromX: { type: Type.NUMBER },
              fromY: { type: Type.NUMBER },
              toX: { type: Type.NUMBER },
              toY: { type: Type.NUMBER },
              label: { type: Type.STRING },
              status: {
                type: Type.STRING,
                description: 'One of: Normal, Delayed, Blocked',
              },
              frameOffset: {
                type: Type.INTEGER,
                description:
                  'Zero-based index of the attached frame (0 to frames.length - 1) where this flow vector is clearest.',
              },
            },
            required: ['fromX', 'fromY', 'toX', 'toY', 'label', 'status'],
          },
        },
      },
      required: ['timiFlowGrade', 'flowSummary', 'flowVectors'],
    },
    stentAssessment: {
      type: Type.OBJECT,
      properties: {
        stentDetected: { type: Type.BOOLEAN },
        stentSummary: {
          type: Type.STRING,
          description:
            'Visual assessment of any visible coronary stent mesh, radiopaque markers, strut expansion, or stent-like radiopacity.',
        },
      },
      required: ['stentDetected', 'stentSummary'],
    },
    findings: {
      type: Type.ARRAY,
      description:
        'Localized visual findings on the X-ray / angiogram with normalized 0-1000 coordinates so the workstation can draw colored squares or circles.',
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          category: {
            type: Type.STRING,
            description:
              'One of: Blockage, Stent, Suspicious, Normal, BloodFlow, Catheter, Calcification',
          },
          shape: {
            type: Type.STRING,
            description:
              'Preferred marker shape: box (colored square/rectangle, especially for Stent or region) or circle (for focal blockage, narrowing, or target point).',
          },
          status: {
            type: Type.STRING,
            description: 'One of: Abnormal, Suspicious, Stent, Normal',
          },
          vesselOrRegion: {
            type: Type.STRING,
            description: 'Anatomical vessel or X-ray region name.',
          },
          label: {
            type: Type.STRING,
            description: 'Short label to render beside the square or circle.',
          },
          description: {
            type: Type.STRING,
            description:
              'Clear explanation of what is visibly happening at this exact point in the image.',
          },
          estimatedSeverityPct: {
            type: Type.NUMBER,
            description:
              'Estimated visual luminal narrowing % (0-100) if blockage/suspicious narrowing, otherwise 0.',
          },
          confidence: {
            type: Type.STRING,
            description: 'One of: High, Moderate, Low',
          },
          frameOffset: {
            type: Type.INTEGER,
            description:
              'Zero-based index of the attached frame (0 to frames.length - 1) where this finding is sharpest.',
          },
          point: {
            type: Type.OBJECT,
            description:
              'Exact focal pinpoint coordinate (x, y) in [0..1000] directly centered on the exact lesion, narrowing, stent strut, or target spot on the artery.',
            properties: {
              x: { type: Type.NUMBER },
              y: { type: Type.NUMBER },
            },
            required: ['x', 'y'],
          },
          box: {
            type: Type.OBJECT,
            description:
              'Tight normalized bounding box in [0..1000] coordinates closely hugging ONLY the focal point or stent (typically 25-85 units wide, NEVER a giant region box).',
            properties: {
              ymin: { type: Type.NUMBER },
              xmin: { type: Type.NUMBER },
              ymax: { type: Type.NUMBER },
              xmax: { type: Type.NUMBER },
            },
            required: ['ymin', 'xmin', 'ymax', 'xmax'],
          },
        },
        required: [
          'id',
          'category',
          'shape',
          'status',
          'vesselOrRegion',
          'label',
          'description',
          'estimatedSeverityPct',
          'confidence',
          'point',
          'box',
        ],
      },
    },
    clinicalReportSummary: {
      type: Type.OBJECT,
      properties: {
        keyFindings: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
        },
        recommendations: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
        },
      },
      required: ['keyFindings', 'recommendations'],
    },
  },
  required: [
    'overallStatus',
    'headline',
    'bloodFlowAssessment',
    'stentAssessment',
    'findings',
    'clinicalReportSummary',
  ],
};

function clampCoord(val: unknown): number {
  const n = typeof val === 'number' && Number.isFinite(val) ? val : 500;
  return Math.max(0, Math.min(1000, n));
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '20mb' }));

  app.post('/api/analyze-angiography', async (req: Request, res: Response) => {
    try {
      const body = (req.body || {}) as AnalyzeRequestBody;
      const mode = body.mode || 'cine_flow';
      const frames = Array.isArray(body.frames) ? body.frames : [];
      const meta = body.metadata || {};

      if (frames.length === 0 && mode !== 'full_report') {
        res.status(400).json({
          error: 'At least one rendered frame image is required for AI visual analysis.',
        });
        return;
      }

      if (frames.length > 4) {
        res.status(400).json({
          error: 'Maximum of 4 frames per analysis request is allowed.',
        });
        return;
      }

      const validFrames = frames.filter(
        (f) =>
          f &&
          typeof f.dataBase64 === 'string' &&
          f.dataBase64.length > 0 &&
          f.dataBase64.length < 8_000_000 &&
          (f.mimeType === 'image/png' || f.mimeType === 'image/jpeg')
      );

      if (validFrames.length !== frames.length) {
        res.status(400).json({
          error: 'Invalid image payload format in request.',
        });
        return;
      }

      const ai = getGeminiClient();

      const systemInstruction = [
        'You are an expert interventional cardiology & medical imaging visual assistant embedded inside a hospital DICOM PACS workstation.',
        'Analyze the provided cardiac angiography / X-ray / StentBoost / ECG frames and study metadata.',
        'Always provide honest, grounded visual observations only — clearly state uncertainty when image resolution, angle, or contrast opacification limits visibility.',
        'PINPOINT PRECISION RULE: Every coordinate in `point` (x, y), `box` (ymin, xmin, ymax, xmax), and `flowVectors` (fromX, fromY, toX, toY) MUST use normalized 0 to 1000 image coordinates where (0,0) is top-left and (1000,1000) is bottom-right.',
        'Place `point` (x, y) EXACTLY on the coronary vessel centerline where the blockage, narrowing, stent strut, suspicious spot, or normal reference point is located.',
        'Keep `box` tightly focused around the exact finding (25-90 units wide/tall). NEVER draw huge vague boxes or large circles covering wide heart regions.',
        'Use shape "box" (colored square) for stents or localized calcifications, and shape "circle" for focal blockages, narrowing, suspicious points, or normal vessel checkpoints.',
        'Always report clearly for every numbered finding what is happening at that exact spot and whether it is a Blockage, Stent, Suspicious, or Normal finding, plus directional blood flow vectors.',
        'Never invent findings not supported by the visual pixels or metadata.',
      ].join(' ');

      const contextLines = [
        `Analysis Mode: ${mode}`,
        `Modality: ${meta.modality || 'XA'}`,
        `Series #${meta.seriesNumber ?? '—'}: ${meta.seriesDescription || 'Unknown Series'}`,
        `C-Arm Projection: ${meta.cArmAngle || 'Unspecified'}`,
        `Coronary Territory Guide: ${meta.coronaryTerritory || 'Unspecified'}`,
        `Cine Rate: ${meta.fps ?? '—'} fps · Total Frames: ${meta.numFrames ?? '—'}`,
        `StentBoost Protocol Flagged: ${meta.isStentBoost ? 'Yes' : 'No'}`,
        `Pixel Calibration: ${meta.pixelSpacingMm || 'Uncalibrated'}`,
      ];

      if (meta.runsSummary) {
        contextLines.push(`\nStudy Runs Overview:\n${meta.runsSummary}`);
      }
      if (meta.qcaFindingsSummary) {
        contextLines.push(
          `\nOperator QCA Measurements Recorded:\n${meta.qcaFindingsSummary}`
        );
      }

      contextLines.push(
        `\nTask: Inspect the ${validFrames.length} attached frame(s) carefully. Highlight every significant point (blockages, stents, suspicious areas, normal reference vessels/flow, catheter tip if visible) with accurate 0-1000 coordinates, flow vectors, and a thorough report.`
      );

      const parts: Array<
        | { text: string }
        | { inlineData: { mimeType: string; data: string } }
      > = [{ text: contextLines.join('\n') }];

      for (const frame of validFrames) {
        parts.push({ text: `Frame: ${frame.label}` });
        parts.push({
          inlineData: {
            mimeType: frame.mimeType,
            data: frame.dataBase64,
          },
        });
      }

      const thinkingLevel =
        mode === 'all_frames' ? ThinkingLevel.LOW : ThinkingLevel.MEDIUM;

      let response;
      let lastErr: unknown;
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          response = await ai.models.generateContent({
            model: 'gemini-4-hydrogen',
            contents: { parts },
            config: {
              systemInstruction,
              responseMimeType: 'application/json',
              responseSchema: ANALYSIS_RESPONSE_SCHEMA,
              thinkingConfig: {
                thinkingLevel,
              },
            },
          });
          break;
        } catch (err) {
          lastErr = err;
          const msg = err instanceof Error ? err.message : String(err);
          const isRetryable =
            msg.includes('429') ||
            msg.includes('503') ||
            msg.includes('RESOURCE_EXHAUSTED') ||
            msg.includes('UNAVAILABLE');
          if (!isRetryable || attempt === 2) {
            throw err;
          }
          await new Promise((r) => setTimeout(r, 450 * Math.pow(2, attempt)));
        }
      }
      if (!response) {
        throw lastErr instanceof Error
          ? lastErr
          : new Error('Gemini request failed.');
      }

      const rawText = (response.text || '').trim();
      if (!rawText) {
        res.status(502).json({
          error: 'Gemini returned an empty response. Please try again.',
        });
        return;
      }

      const parsed = JSON.parse(rawText) as {
        overallStatus?: string;
        headline?: string;
        bloodFlowAssessment?: {
          timiFlowGrade?: string;
          flowSummary?: string;
          flowVectors?: Array<{
            fromX: number;
            fromY: number;
            toX: number;
            toY: number;
            label: string;
            status: string;
          }>;
        };
        stentAssessment?: {
          stentDetected?: boolean;
          stentSummary?: string;
        };
        findings?: Array<{
          id: string;
          category: string;
          shape: string;
          status: string;
          vesselOrRegion: string;
          label: string;
          description: string;
          estimatedSeverityPct: number;
          confidence: string;
          frameOffset?: number;
          point?: { x: number; y: number };
          box: { ymin: number; xmin: number; ymax: number; xmax: number };
        }>;
        clinicalReportSummary?: {
          keyFindings?: string[];
          recommendations?: string[];
        };
      };

      // Sanitize & clamp coordinates cleanly
      const sanitized = {
        overallStatus: parsed.overallStatus || 'Inconclusive',
        headline: parsed.headline || 'Visual inspection completed.',
        bloodFlowAssessment: {
          timiFlowGrade:
            parsed.bloodFlowAssessment?.timiFlowGrade || 'Not Determined',
          flowSummary:
            parsed.bloodFlowAssessment?.flowSummary ||
            'No flow assessment returned.',
          flowVectors: (parsed.bloodFlowAssessment?.flowVectors || []).map(
            (v) => ({
              fromX: clampCoord(v.fromX),
              fromY: clampCoord(v.fromY),
              toX: clampCoord(v.toX),
              toY: clampCoord(v.toY),
              label: String(v.label || 'Flow'),
              status:
                v.status === 'Delayed' || v.status === 'Blocked'
                  ? v.status
                  : 'Normal',
              frameOffset:
                typeof (v as { frameOffset?: number }).frameOffset === 'number'
                  ? Math.max(
                      0,
                      Math.min(
                        validFrames.length - 1,
                        Math.round((v as { frameOffset?: number }).frameOffset!)
                      )
                    )
                  : undefined,
            })
          ),
        },
        stentAssessment: {
          stentDetected: Boolean(parsed.stentAssessment?.stentDetected),
          stentSummary:
            parsed.stentAssessment?.stentSummary ||
            'No stent commentary returned.',
        },
        findings: (parsed.findings || []).map((f, idx) => {
          const ymin = clampCoord(f.box?.ymin);
          const xmin = clampCoord(f.box?.xmin);
          const ymax = Math.max(ymin + 15, clampCoord(f.box?.ymax));
          const xmax = Math.max(xmin + 15, clampCoord(f.box?.xmax));
          const px =
            typeof f.point?.x === 'number' && Number.isFinite(f.point.x)
              ? clampCoord(f.point.x)
              : (xmin + xmax) / 2;
          const py =
            typeof f.point?.y === 'number' && Number.isFinite(f.point.y)
              ? clampCoord(f.point.y)
              : (ymin + ymax) / 2;

          return {
            id: f.id || `ai_f_${idx + 1}`,
            indexNumber: idx + 1,
            frameOffset:
              typeof f.frameOffset === 'number' && Number.isFinite(f.frameOffset)
                ? Math.max(
                    0,
                    Math.min(validFrames.length - 1, Math.round(f.frameOffset))
                  )
                : 0,
            category: f.category || 'Suspicious',
            shape: f.shape === 'box' ? 'box' : 'circle',
            status: f.status || 'Suspicious',
            vesselOrRegion: f.vesselOrRegion || 'Region',
            label: f.label || f.category || 'Finding',
            description: f.description || '',
            estimatedSeverityPct: Math.max(
              0,
              Math.min(100, Number(f.estimatedSeverityPct) || 0)
            ),
            confidence: f.confidence || 'Moderate',
            point: { x: px, y: py },
            box: {
              ymin,
              xmin,
              ymax: Math.min(1000, ymax),
              xmax: Math.min(1000, xmax),
            },
          };
        }),
        clinicalReportSummary: {
          keyFindings: parsed.clinicalReportSummary?.keyFindings || [],
          recommendations: parsed.clinicalReportSummary?.recommendations || [],
        },
        analyzedAt: new Date().toISOString(),
        modelUsed: 'gemini-4-hydrogen',
      };

      res.json(sanitized);
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Gemini AI analysis failed.';
      const status =
        message.includes('API_KEY') || message.includes('PERMISSION_DENIED')
          ? 403
          : message.includes('429') || message.includes('RESOURCE_EXHAUSTED')
            ? 429
            : 500;
      res.status(status).json({ error: message });
    }
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`CardioPACS server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
