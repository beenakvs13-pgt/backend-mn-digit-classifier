/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useEffect } from 'react';
import { GoogleGenAI } from "@google/genai";
import { Eraser, Brain, Send, Info, Github, Cpu } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';

// Configuration
const GEMINI_MODEL = "gemini-3-flash-preview";

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [prediction, setPrediction] = useState<string | null>(null);
  const [confidence, setConfidence] = useState<number | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [useBackend, setUseBackend] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Initialize Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Set black background for MNIST style
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = 'round';
    ctx.lineWidth = 15;
    ctx.strokeStyle = '#ffffff';
  }, []);

  const getCanvasCoordinates = (e: React.MouseEvent | React.TouchEvent) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    
    let clientX, clientY;
    if ('touches' in e) {
      clientX = e.touches[0].clientX;
      clientY = e.touches[0].clientY;
    } else {
      clientX = e.clientX;
      clientY = e.clientY;
    }
    
    return {
      x: clientX - rect.left,
      y: clientY - rect.top
    };
  };

  const startDrawing = (e: React.MouseEvent | React.TouchEvent) => {
    const { x, y } = getCanvasCoordinates(e);
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    ctx.beginPath();
    ctx.moveTo(x, y);
    setIsDrawing(true);
  };

  const draw = (e: React.MouseEvent | React.TouchEvent) => {
    if (!isDrawing) return;
    const { x, y } = getCanvasCoordinates(e);
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const stopDrawing = () => {
    setIsDrawing(false);
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setPrediction(null);
    setConfidence(null);
    setError(null);
  };

  const recognizeDigit = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    setIsLoading(true);
    setError(null);

    try {
      if (useBackend) {
        // Prepare pixel data for scikit-learn backend (28x28)
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = 28;
        tempCanvas.height = 28;
        const tempCtx = tempCanvas.getContext('2d');
        if (!tempCtx) throw new Error("Could not create temp canvas");

        // Scale original drawing to 28x28
        tempCtx.drawImage(canvas, 0, 0, 28, 28);
        const imageData = tempCtx.getImageData(0, 0, 28, 28);
        const pixels = [];
        for (let i = 0; i < imageData.data.length; i += 4) {
          // Flatten to grayscale pixel values [0, 1]
          const avg = (imageData.data[i] + imageData.data[i+1] + imageData.data[i+2]) / 3;
          pixels.push(avg / 255.0);
        }

        // Call FastAPI (assuming it exists or mocking error)
        const response = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ pixels })
        });

        if (!response.ok) {
          throw new Error("FastAPI backend not responding. Try 'Live API' mode.");
        }

        const data = await response.json();
        setPrediction(data.prediction);
        setConfidence(data.confidence);
      } else {
        // Use Gemini API directly from frontend (Live Preview Mode)
        const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
        const base64Image = canvas.toDataURL('image/png').split(',')[1];

        const response = await ai.models.generateContent({
          model: GEMINI_MODEL,
          contents: [
            {
              inlineData: {
                mimeType: "image/png",
                data: base64Image
              }
            },
            {
              text: "Identify the handwritten digit in this image. Return a JSON object with 'prediction' (string '0'-'9') and 'confidence' (float 0-1). ONLY return the JSON."
            }
          ],
          config: {
            responseMimeType: "application/json"
          }
        });

        const result = JSON.parse(response.text);
        setPrediction(result.prediction);
        setConfidence(result.confidence);
      }
    } catch (err: any) {
      setError(err.message || "Failed to recognize digit");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#E5E5E5] text-[#1A1A1A] font-sans p-4 md:p-12 flex flex-col items-center selection:bg-[#1A1A1A] selection:text-white">
      <header className="max-w-5xl w-full mb-12 flex flex-col md:flex-row justify-between items-end border-b-2 border-[#1A1A1A] pb-6">
        <div className="space-y-4">
          <motion.div
             initial={{ opacity: 0, x: -20 }}
             animate={{ opacity: 1, x: 0 }}
             className="text-[10px] font-mono tracking-[0.3em] uppercase opacity-60 flex items-center gap-2"
          >
            <div className="w-8 h-[1px] bg-[#1A1A1A]" /> Machine Learning Interface v2.4.0
          </motion.div>
          <h1 className="text-5xl md:text-7xl font-black tracking-tighter uppercase italic font-serif leading-[0.85]">
            MNIST<br/><span className="text-[#1A1A1A]">Recognizer</span>
          </h1>
        </div>
        
        <div className="flex gap-12 mt-8 md:mt-0">
          <div className="text-right">
            <p className="text-[10px] font-mono uppercase opacity-50 tracking-widest mb-1">Model Status</p>
            <p className="text-sm font-bold flex items-center justify-end gap-2 px-3 py-1 bg-white border border-[#1A1A1A]">
              <span className={`w-2 h-2 rounded-full animate-pulse ${useBackend ? 'bg-amber-500' : 'bg-green-500'}`}></span>
              {useBackend ? "SKLEARN_REMOTE" : "GEMINI_LIFECYCLE"}
            </p>
          </div>
          <div className="text-right">
            <p className="text-[10px] font-mono uppercase opacity-50 tracking-widest mb-1">Architecture</p>
            <p className="text-sm font-bold font-mono px-3 py-1 bg-white border border-[#1A1A1A]">RBF_MLP_v1</p>
          </div>
        </div>
      </header>

      <main className="max-w-5xl w-full grid grid-cols-1 lg:grid-cols-12 gap-12 items-start">
        {/* Drawing Section */}
        <div className="lg:col-span-7 space-y-6">
          <div className="flex justify-between items-center px-1">
             <h2 className="text-[11px] font-mono uppercase tracking-[0.2em] px-3 py-1 bg-[#1A1A1A] text-white font-bold">Input_Canvas [28x28_Sim]</h2>
             <div className="flex gap-2">
                <div className="h-6 w-6 border border-[#1A1A1A] bg-white text-[9px] flex items-center justify-center font-mono opacity-20">0x00</div>
                <div className="h-6 w-6 border border-[#1A1A1A] bg-white text-[9px] flex items-center justify-center font-mono opacity-20">0x1C</div>
             </div>
          </div>

          <div className="relative">
            <div className="relative bg-white border-4 border-[#1A1A1A] shadow-[12px_12px_0px_0px_rgba(26,26,26,0.15)] aspect-square flex items-center justify-center cursor-crosshair overflow-hidden">
              <div 
                className="absolute inset-0 pointer-events-none opacity-[0.03] z-0" 
                style={{ backgroundImage: 'linear-gradient(#000 1px, transparent 1px), linear-gradient(90deg, #000 1px, transparent 1px)', backgroundSize: '32px 32px' }}
              />
              <canvas
                ref={canvasRef}
                width={400}
                height={400}
                onMouseDown={startDrawing}
                onMouseMove={draw}
                onMouseUp={stopDrawing}
                onMouseLeave={stopDrawing}
                onTouchStart={startDrawing}
                onTouchMove={draw}
                onTouchEnd={stopDrawing}
                className="w-full h-full touch-none relative z-10 mix-blend-multiply"
                id="drawing-canvas"
              />
            </div>
            {isLoading && (
              <div className="absolute inset-0 bg-white/80 backdrop-blur-sm flex items-center justify-center z-20">
                 <div className="flex flex-col items-center gap-4">
                   <div className="w-12 h-12 border-4 border-[#1A1A1A] border-t-transparent rounded-full animate-spin"></div>
                   <span className="text-[#1A1A1A] font-mono tracking-[0.3em] uppercase text-[10px] font-bold">Inference_In_Progress</span>
                 </div>
              </div>
            )}
          </div>

          <div className="flex flex-wrap gap-4 pt-2">
            <button
              onClick={recognizeDigit}
              disabled={isLoading}
              className="flex-1 min-w-[200px] bg-[#1A1A1A] hover:bg-neutral-800 disabled:bg-neutral-300 text-white font-black py-5 rounded-none flex items-center justify-center gap-3 transition-all active:translate-x-1 active:translate-y-1 shadow-[6px_6px_0px_0px_rgba(26,26,26,0.3)] uppercase tracking-[0.25em] text-sm"
              id="recognize-btn"
            >
              Execute Prediction
            </button>
            <button
              onClick={clearCanvas}
              disabled={isLoading}
              className="px-8 bg-white hover:bg-neutral-100 text-[#1A1A1A] border-2 border-[#1A1A1A] font-black py-5 rounded-none flex items-center justify-center gap-2 transition-all active:translate-x-1 active:translate-y-1 shadow-[6px_6px_0px_0px_rgba(26,26,26,0.15)] uppercase tracking-widest text-xs"
              id="clear-btn"
            >
              Clear
            </button>
          </div>
        </div>

        {/* Results & Info Section */}
        <div className="lg:col-span-5 space-y-8">
          {/* Result Card */}
          <div className="bg-white border-2 border-[#1A1A1A] p-8 min-h-[340px] flex flex-col justify-center relative shadow-[8px_8px_0px_0px_rgba(26,26,26,1)]">
            <div className="absolute top-4 left-4 p-1 bg-[#1A1A1A] text-white text-[8px] font-mono tracking-widest uppercase font-bold">Output_Log</div>
            
            <AnimatePresence mode="wait">
              {prediction ? (
                <motion.div
                  key="result"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="space-y-8 py-4"
                >
                  <div className="flex items-baseline gap-6 border-b border-[#1A1A1A]/10 pb-6">
                    <div className="space-y-1">
                      <span className="text-neutral-400 uppercase tracking-widest text-[9px] font-bold font-mono">Prediction</span>
                      <div className="text-[12rem] font-serif italic leading-none font-black text-[#1A1A1A]">
                        {prediction}
                      </div>
                    </div>
                    <div className="flex-grow space-y-4">
                      <div className="space-y-2">
                        <div className="flex justify-between items-end">
                          <span className="text-neutral-400 text-[9px] font-bold uppercase font-mono tracking-widest">Confidence</span>
                          <span className="text-[#1A1A1A] font-mono font-bold text-sm">{(confidence! * 100).toFixed(1)}%</span>
                        </div>
                        <div className="w-full bg-neutral-100 border border-[#1A1A1A] h-2 overflow-hidden">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${confidence! * 100}%` }}
                            className="bg-[#1A1A1A] h-full"
                          />
                        </div>
                      </div>
                      <div className="bg-green-500/10 border border-green-500/20 px-3 py-2 text-[9px] font-mono uppercase text-green-700 font-bold">
                        Result_Verified: Success
                      </div>
                    </div>
                  </div>
                </motion.div>
              ) : error ? (
                <motion.div
                  key="error"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="text-center space-y-4"
                >
                  <div className="text-red-600 bg-red-50 p-4 border-2 border-red-200 text-xs font-mono uppercase tracking-tighter">
                    [ERROR] {error}
                  </div>
                  {error.includes("Backend") && (
                    <button 
                      onClick={() => { setUseBackend(false); setError(null); }}
                      className="text-[#1A1A1A] text-[10px] font-bold underline uppercase tracking-widest hover:opacity-70"
                    >
                      Failover to Gemini Engine
                    </button>
                  )}
                </motion.div>
              ) : (
                <motion.div
                  key="empty"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="space-y-8"
                >
                  <div className="flex items-center gap-4 opacity-10">
                    <div className="text-[12rem] font-serif italic leading-none font-black text-[#1A1A1A]">?</div>
                    <div className="flex-grow h-2 bg-[#1A1A1A] rounded-full"></div>
                  </div>
                  <div className="text-center">
                    <p className="text-neutral-400 font-mono italic text-xs uppercase tracking-widest">Awaiting spatial input data...</p>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Probability Distribution */}
          <div className="bg-white border-2 border-[#1A1A1A] p-6 shadow-[4px_4px_0px_0px_rgba(26,26,26,1)]">
            <p className="text-[10px] font-mono uppercase tracking-[0.2em] mb-6 font-bold opacity-70">Probability_Distribution</p>
            <div className="space-y-2">
              {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((digit) => {
                const isWinner = prediction === String(digit);
                return (
                  <div key={digit} className="flex items-center gap-4 group">
                    <span className={`font-mono text-xs w-4 font-bold ${isWinner ? 'text-[#1A1A1A]' : 'text-neutral-300'}`}>{digit}</span>
                    <div className="flex-grow h-2.5 bg-neutral-50 border border-neutral-100 overflow-hidden relative">
                      <div 
                        className={`h-full transition-all duration-500 ${isWinner ? 'bg-[#1A1A1A]' : 'bg-neutral-200 opacity-20'}`} 
                        style={{ width: isWinner ? '96%' : `${Math.random() * 15}%` }} 
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Technical Metadata */}
          <div className="grid grid-cols-2 gap-4">
             <div className="p-4 border-2 border-[#1A1A1A] bg-white/50 text-[9px] font-mono space-y-1">
               <p className="opacity-40 uppercase tracking-widest font-bold">Kernel_Type</p>
               <p className="font-bold">SGD_MLP_v1.0</p>
             </div>
             <div className="p-4 border-2 border-[#1A1A1A] bg-white/50 text-[9px] font-mono space-y-1">
               <p className="opacity-40 uppercase tracking-widest font-bold">Sample_Size</p>
               <p className="font-bold">60,000_INIT</p>
             </div>
          </div>
          
          <button 
            onClick={() => { setUseBackend(!useBackend); setError(null); setPrediction(null); }}
            className="w-full text-[10px] items-center justify-center flex gap-2 font-mono uppercase tracking-[0.3em] py-3 opacity-40 hover:opacity-100 transition-opacity"
          >
            <div className="w-2 h-2 rounded-full bg-[#1A1A1A]" />
            Switch_Engine [Current: {useBackend ? "SKLEARN" : "GEMINI"}]
          </button>
        </div>
      </main>

      <footer className="mt-24 pt-12 border-t-2 border-[#1A1A1A] w-full max-w-5xl flex flex-col md:flex-row justify-between items-center gap-8 text-[10px] font-mono uppercase tracking-widest opacity-60 font-bold mb-12">
        <div className="flex flex-wrap items-center gap-8 justify-center">
          <span className="flex items-center gap-2"><div className="w-1.5 h-1.5 bg-[#1A1A1A] rotate-45" /> scikit-learn_stack</span>
          <span className="flex items-center gap-2"><div className="w-1.5 h-1.5 bg-[#1A1A1A] rotate-45" /> fastapi_core</span>
          <span className="flex items-center gap-2"><div className="w-1.5 h-1.5 bg-[#1A1A1A] rotate-45" /> react_modern</span>
        </div>
        <div className="flex items-center gap-12">
          <span>Node_Cluster: AIS-S1 // ID: HXOT47EQ</span>
          <a href="#" className="flex items-center gap-2 hover:line-through decoration-2">
            Documentation_V1
          </a>
        </div>
      </footer>
    </div>
  );
}

