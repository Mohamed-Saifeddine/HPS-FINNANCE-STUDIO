import React from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/inter'
import App from './App.jsx'
import './App.css'

// Restore last theme choice BEFORE React renders — set on <html> so CSS
// custom-property overrides apply on the first paint (no light-mode flash).
try {
  const saved = localStorage.getItem('hps-theme')
  if (saved === 'dark' || saved === 'light') document.documentElement.dataset.theme = saved
} catch { /* Safari private mode */ }

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
