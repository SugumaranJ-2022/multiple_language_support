import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { Layout } from './components/layout/Layout';
import { LiveTranslator } from './pages/LiveTranslator';
import { ModelModules } from './pages/ModelModules';
import { ConversationMode } from './pages/ConversationMode';
import { History } from './pages/History';
import { Settings } from './pages/Settings';

export function App() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<Navigate to="/live" replace />} />
            <Route path="/live" element={<LiveTranslator />} />
            <Route path="/modules" element={<ModelModules />} />
            <Route path="/conversation" element={<ConversationMode />} />
            <Route path="/history" element={<History />} />
            <Route path="/settings" element={<Settings />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ThemeProvider>
  );
}

export default App;
