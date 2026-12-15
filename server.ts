import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const IS_PROD = process.env.NODE_ENV === 'production';

function resolvePort(): number {
  const portFlagIdx = process.argv.indexOf('--port');
  if (portFlagIdx !== -1 && process.argv[portFlagIdx + 1]) {
    const parsed = Number(process.argv[portFlagIdx + 1]);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  if (!IS_PROD) {
    const envPort = Number(process.env.PORT);
    const nginxPort = Number(process.env.NGINX_PORT);
    if (Number.isFinite(envPort) && envPort > 0 && envPort !== nginxPort) {
      return envPort;
    }
    return Number(process.env.DEFAULT_APP_PORT) || 3000;
  }
  return Number(process.env.PORT) || 3000;
}

const PORT = resolvePort();

type AiProviderId = 'gemini' | 'openai' | 'anthropic' | 'custom';

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured in Settings > Secrets. Add it to enable Gemini AI analysis.'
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

function getProviderCatalog() {
  return [
    {
      id: 'gemini' as const,
      label: 'Google Gemini',
      model: 'gemini-4-hydrogen',
      configured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      secretHint: 'GEMINI_API_KEY',
    },
    {
      id: 'openai' as const,
      label: 'ChatGPT (OpenAI)',
      model: process.env.OPENAI_MODEL?.trim() || 'gpt-4o',
      configured: Boolean(process.env.OPENAI_API_KEY?.trim()),
      secretHint: 'OPENAI_API_KEY',
    },
    {
      id: 'anthropic' as const,
      label: 'Claude (Anthropic)',
      model: process.env.ANTHROPIC_MODEL?.trim() || 'claude-sonnet-4-20250514',
      configured: Boolean(process.env.ANTHROPIC_API_KEY?.trim()),
      secretHint: 'ANTHROPIC_API_KEY',
    },
    {
      id: 'custom' as const,
      label: 'Custom AI (OpenAI-Compatible)',
      model: process.env.CUSTOM_AI_MODEL?.trim() || 'custom-vision',
      configured: Boolean(
        process.env.CUSTOM_AI_API_KEY?.trim() &&
          process.env.CUSTOM_AI_BASE_URL?.trim()
      ),
      secretHint: 'CUSTOM_AI_API_KEY & CUSTOM_AI_BASE_URL',
    },
  ];
}

function validateExternalEndpoint(rawUrl: string): string {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    throw new Error('CUSTOM_AI_BASE_URL must be a valid http or https URL.');
  }
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new Error('CUSTOM_AI_BASE_URL must use https: or http:.');
  }
  const host = parsed.hostname.toLowerCase();
  if (
    host === '169.254.169.254' ||
    host === 'metadata.google.internal' ||
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '::1' ||
    host.startsWith('10.') ||
    host.startsWith('192.168.') ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(host)
  ) {
    throw new Error(
      'CUSTOM_AI_BASE_URL cannot target private, loopback, or metadata addresses.'
    );
  }
  return parsed.toString().replace(/\/+$/, '');
}

function extractJsonText(raw: string): string {
  const trimmed = raw.trim();
  const fenceMatch = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fenceMatch) return fenceMatch[1].trim();
  const firstBrace = trimmed.indexOf('{');
  const lastBrace = trimmed.lastIndexOf('}');
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    return trimmed.slice(firstBrace, lastBrace + 1);
  }
  return trimmed;
}

interface IncomingFrame {
  label: string;
  mimeType: string;
  dataBase64: string;
}

interface AnalyzeRequestBody {
  provider?: AiProviderId;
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
        'Concise, expert clinical summary of coronary/angiographic status, flow, and key focal findings.',
    },
    bloodFlowAssessment: {
      type: Type.OBJECT,
      properties: {
        timiFlowGrade: {
          type: Type.STRING,
          description:
            'Estimated contrast perfusion / TIMI flow grade (e.g. TIMI 3 Brisk Flow, TIMI 2 Delayed Flow, TIMI 0-1 Reduced/Absent Flow, or N/A for static non-contrast images).',
        },
        flowSummary: {
          type: Type.STRING,
          description:
            'Detailed clinical assessment of contrast dye entry, opacification velocity, luminal continuity, collateral filling, distal runoff, or washout delay.',
        },
        flowVectors: {
          type: Type.ARRAY,
          description:
            'Curved directional blood/fluid flow paths traced along visible opacified vessels in normalized 0-1000 coordinates.',
          items: {
            type: Type.OBJECT,
            properties: {
              fromX: { type: Type.NUMBER },
              fromY: { type: Type.NUMBER },
              ctrlX: {
                type: Type.NUMBER,
                description:
                  'Quadratic curve midpoint X (0-1000) hugging the curved artery centerline between from and to.',
              },
              ctrlY: {
                type: Type.NUMBER,
                description:
                  'Quadratic curve midpoint Y (0-1000) hugging the curved artery centerline between from and to.',
              },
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
            'Detailed assessment of any coronary stent mesh, radiopaque balloon/stent markers, strut expansion, edge restenosis, or absence of metallic hardware.',
        },
      },
      required: ['stentDetected', 'stentSummary'],
    },
    findings: {
      type: Type.ARRAY,
      description:
        'Precisely localized visual findings in normalized 0-1000 coordinates with comprehensive clinical explanation.',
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
              'Preferred visual highlight shape: box (for Stent/Calcification) or circle (for focal blockage, narrowing, suspicious spot, or normal reference).',
          },
          status: {
            type: Type.STRING,
            description: 'One of: Abnormal, Suspicious, Stent, Normal',
          },
          vesselOrRegion: {
            type: Type.STRING,
            description: 'Exact anatomical vessel segment or X-ray region name.',
          },
          label: { type: Type.STRING },
          description: {
            type: Type.STRING,
            description:
              'Comprehensive interventional cardiology explanation of morphology, lumen caliber change, flow impact, and visual certainty at this pinpoint.',
          },
          estimatedSeverityPct: {
            type: Type.NUMBER,
            description:
              'Estimated visual diameter stenosis % (0-100) if narrowing/blockage, otherwise 0.',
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
              'Exact focal pinpoint coordinate (x, y) in [0..1000] directly centered on the exact lesion, narrowing, stent strut, or vessel spot.',
            properties: {
              x: { type: Type.NUMBER },
              y: { type: Type.NUMBER },
            },
            required: ['x', 'y'],
          },
          box: {
            type: Type.OBJECT,
            description:
              'Tight normalized bounding box in [0..1000] coordinates closely hugging ONLY the focal spot or stent (25-85 units wide, NEVER a giant region box).',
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

async function fetchWithRetry(
  url: string,
  init: RequestInit
): Promise<globalThis.Response> {
  let lastErr: unknown;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const res = await fetch(url, init);
      if (
        (res.status === 429 || res.status === 503 || res.status === 529) &&
        attempt < 2
      ) {
        await new Promise((r) => setTimeout(r, 450 * Math.pow(2, attempt)));
        continue;
      }
      return res;
    } catch (err) {
      lastErr = err;
      if (attempt === 2) throw err;
      await new Promise((r) => setTimeout(r, 450 * Math.pow(2, attempt)));
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('Upstream request failed.');
}

async function runGeminiProvider(
  systemInstruction: string,
  contextPrompt: string,
  validFrames: IncomingFrame[],
  mode: string
): Promise<{ rawText: string; modelUsed: string }> {
  const ai = getGeminiClient();
  const parts: Array<
    { text: string } | { inlineData: { mimeType: string; data: string } }
  > = [{ text: contextPrompt }];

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
  return {
    rawText: (response.text || '').trim(),
    modelUsed: 'gemini-4-hydrogen',
  };
}

// Standard Gemini AI backend integration

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/ai-providers', (_req: Request, res: Response) => {
    res.json({ providers: getProviderCatalog() });
  });

  app.post('/api/analyze-angiography', async (req: Request, res: Response) => {
    try {
      const body = (req.body || {}) as AnalyzeRequestBody;
      const provider: AiProviderId =
        body.provider === 'openai' ||
        body.provider === 'anthropic' ||
        body.provider === 'custom'
          ? body.provider
          : 'gemini';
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

      const systemInstruction = [
        'You are a board-certified interventional cardiologist & quantitative coronary angiography (QCA) imaging specialist embedded inside a hospital DICOM PACS workstation.',
        'Systematically inspect every visible coronary vessel segment (LMCA, prox/mid/distal LAD, Diagonal, LCx, OM, RCA, PDA/PLV), contrast fluid bolus progression, focal stenoses/occlusions, thrombus haziness, dissection planes, calcifications, guide catheters/wires, and deployed stents.',
        'Always remain clinically honest and grounded exclusively in visible radiographic evidence — explicitly note when overlap, foreshortening, low contrast opacification, or C-arm projection limits assessment.',
        'PINPOINT COORDINATE PRECISION: Every coordinate in `point` (x, y), `box` (ymin, xmin, ymax, xmax), and `flowVectors` (fromX, fromY, ctrlX, ctrlY, toX, toY) MUST use normalized 0 to 1000 image coordinates where (0,0) is top-left and (1000,1000) is bottom-right.',
        'Place `point` (x, y) EXACTLY on the dark contrast-filled coronary lumen centerline at the exact stenosis/blockage nadir, stent segment center, suspicious haziness, or normal patent reference point.',
        'Trace `flowVectors` smoothly along the curved artery anatomy by providing accurate `ctrlX, ctrlY` curve midpoints between `from` and `to` so fluid flow animation stays directly inside the vessel lumen.',
        'Keep `box` tightly focused around ONLY the exact lesion or stent (25-85 units wide/tall). NEVER draw huge vague boxes.',
        'Use shape "box" for stents/calcifications and shape "circle" for focal blockages, suspicious narrowing, or normal reference vessels.',
        'Provide thorough, high-detail professional explanations in `description`, `flowSummary`, `stentSummary`, and `clinicalReportSummary`.',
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
        `\nTask: Inspect the ${validFrames.length} attached high-resolution frame(s) carefully. Trace curved coronary blood/contrast flow vectors along visible arteries, and pinpoint every focal blockage, stent, suspicious segment, calcification, and normal patent landmark with exact 0-1000 coordinates and thorough interventional detail.`
      );

      const contextPrompt = contextLines.join('\n');

      const providerOut = await runGeminiProvider(
        systemInstruction,
        contextPrompt,
        validFrames,
        mode
      );

      if (!providerOut.rawText) {
        res.status(502).json({
          error: 'The selected AI provider returned an empty response. Please try again.',
        });
        return;
      }

      const parsed = JSON.parse(providerOut.rawText) as {
        overallStatus?: string;
        headline?: string;
        bloodFlowAssessment?: {
          timiFlowGrade?: string;
          flowSummary?: string;
          flowVectors?: Array<{
            fromX: number;
            fromY: number;
            ctrlX?: number;
            ctrlY?: number;
            toX: number;
            toY: number;
            label: string;
            status: string;
            frameOffset?: number;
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
            (v) => {
              const fx = clampCoord(v.fromX);
              const fy = clampCoord(v.fromY);
              const tx = clampCoord(v.toX);
              const ty = clampCoord(v.toY);
              const cx =
                typeof v.ctrlX === 'number' && Number.isFinite(v.ctrlX)
                  ? clampCoord(v.ctrlX)
                  : (fx + tx) / 2;
              const cy =
                typeof v.ctrlY === 'number' && Number.isFinite(v.ctrlY)
                  ? clampCoord(v.ctrlY)
                  : (fy + ty) / 2;
              return {
                fromX: fx,
                fromY: fy,
                ctrlX: cx,
                ctrlY: cy,
                toX: tx,
                toY: ty,
                label: String(v.label || 'Flow'),
                status:
                  v.status === 'Delayed' || v.status === 'Blocked'
                    ? v.status
                    : 'Normal',
                frameOffset:
                  typeof v.frameOffset === 'number'
                    ? Math.max(
                        0,
                        Math.min(validFrames.length - 1, Math.round(v.frameOffset))
                      )
                    : undefined,
              };
            }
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
        modelUsed: providerOut.modelUsed,
        providerUsed: provider,
      };

      res.json(sanitized);
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'AI angiography analysis failed.';
      const status =
        message.includes('API_KEY') ||
        message.includes('PERMISSION_DENIED') ||
        message.includes('not configured')
          ? 403
          : message.includes('429') || message.includes('RESOURCE_EXHAUSTED')
            ? 429
            : 500;
      res.status(status).json({ error: message });
    }
  });

  const httpServer = http.createServer(app);

  if (!IS_PROD) {
    const viteReady = (async () => {
      const { createServer: createViteServer } = await import('vite');
      const vite = await createViteServer({
        server: {
          middlewareMode: true,
          hmr: process.env.DISABLE_HMR !== 'true',
          ws:
            process.env.DISABLE_HMR === 'true'
              ? false
              : { server: httpServer },
        },
        appType: 'spa',
      });
      return vite.middlewares;
    })();

    // Surface Vite initialization failures clearly if anything fails
    viteReady.catch((err) => {
      console.error('Vite middleware initialization failed:', err);
    });

    app.use((req, res, next) => {
      viteReady.then(
        (middlewares) => middlewares(req, res, next),
        (err) => next(err)
      );
    });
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

  await new Promise<void>((resolve) => {
    httpServer.listen(PORT, '0.0.0.0', () => {
      console.log(`CardioPACS server listening on http://0.0.0.0:${PORT}`);
      resolve();
    });
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
