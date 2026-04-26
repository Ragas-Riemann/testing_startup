// AnalyticsDashboard.js

import React, { useState, useEffect, useRef } from 'react';
import StatCard from './StatCard';
import RecognitionResult from './RecognitionResult';
import RFIDScanner from './RFIDScanner';
import AuditRetentionModal from './AuditRetentionModal';
import ExportModal from './ExportModal';
import RecentLogs from './RecentLogs';
import LiveCameraPanel from './LiveCameraPanel';
import './AnalyticsDashboard.css';

// ── Tunables ───────────────────────────────────────────────────────────────
// How long a scan-result card stays on screen (controlled solely by the
// result-queue's auto-remove timer). Applies to both successful and failed
// scans so users can read the details before it rolls off the queue.
const SCAN_RESULT_DISPLAY_MS = 10000;

// How long we wait before resetting ephemeral scan state (faceScanned,
// testResult, rfidDetected, …) and restarting the face-scanning loop.
// Deliberately short so the scanner is live again almost immediately —
// the previous user's result CARD remains on screen via the queue's own
// independent timer, so there's no conflict between "result still visible"
// and "ready for next user". Multiple people can tap back-to-back.
const SCAN_RESTART_DELAY_MS = 600;

function AnalyticsDashboard({ stats, recognition, dateTime, onStatsUpdate, visitorMode }) {
  const [users, setUsers] = useState([]);
  const [selectedUserId, setSelectedUserId] = useState('');
  const [isCapturing, setIsCapturing] = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [error, setError] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [localStats, setLocalStats] = useState(stats || {
    total_entries: 0,
    total_exit: 0,
    total_logs: 0,
    students_entered: 0,
    staff_entered: 0,
    failed_scans: 0
  });
  const [isRefreshing, setIsRefreshing] = useState(false);
  
  const [rfidDetected, setRfidDetected] = useState(null);
  const [rfidUser, setRfidUser] = useState(null);
  const [isRFIDMode, setIsRFIDMode] = useState(false);
  
  const [faceScanned, setFaceScanned] = useState(false);
  const [scannedUserName, setScannedUserName] = useState('');
  
  const [showAuditRetentionModal, setShowAuditRetentionModal] = useState(false);
  
  const [showExportModal, setShowExportModal] = useState(false);
  
  const [showRegistrationSuccess, setShowRegistrationSuccess] = useState(false);
  
  // Queue of last 3 recognition results
  const [resultQueue, setResultQueue] = useState([]);
  const resultQueueTimersRef = useRef({});

  // Bumped whenever a new scan happens so <RecentLogs /> refreshes immediately.
  const [logsRefreshKey, setLogsRefreshKey] = useState(0);

  // Toggles the inline "Live Camera" panel on the left side of the dashboard.
  // When true, the layout switches to a split view (camera + dashboard).
  // When false, the dashboard renders at full width as before.
  const [liveCameraOpen, setLiveCameraOpen] = useState(false);
  const toggleLiveCamera = () => setLiveCameraOpen((prev) => !prev);

  // Which summary card is active as a filter for the Recent Logs list.
  // Allowed values map directly to the stat cards:
  //   'logs'     → Total Logs      (all successful attendance — TIME IN + TIME OUT)
  //   'entries'  → Total Entries   (TIME IN records only)
  //   'exit'     → Total Exit      (TIME OUT records only)
  //   'students' → Total Students Entered  (student TIME IN records only)
  //   'staff'    → Total Staffs Entered    (staff TIME IN records only)
  //   'failed'   → Failed Scans    (failed scan attempts only)
  const [selectedFilter, setSelectedFilter] = useState('logs');

  // Toggle: clicking the active card deselects it (falls back to 'logs',
  // which shows all successful attendance).
  const handleFilterSelect = (key) => {
    setSelectedFilter(prev => (prev === key ? 'logs' : key));
  };

  // ── VISITOR MODE STATE ──────────────────────────────────────────────────
  const [visitorCapturing, setVisitorCapturing] = useState(false);
  const visitorCaptureTimerRef = useRef(null);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const captureIntervalRef = useRef(null);
  const cameraWindowRef = useRef(null);
  const faceTimeoutRef = useRef(null);
  const lastFaceTimeRef = useRef(Date.now());
  const lastCheckedDateRef = useRef(new Date().toDateString());

  // ── CONCURRENCY GUARDS ──────────────────────────────────────────
  // Prevents multiple simultaneous face recognition HTTP requests
  const isRecognizingRef = useRef(false);
  // Prevents duplicate "restart recognition in 500ms" timers stacking up
  const recognitionRestartTimerRef = useRef(null);

  const [registerModalOpen, setRegisterModalOpen] = useState(false);
  const [registerForm, setRegisterForm] = useState({
    full_name: '',
    id_no: '',
    department: '',
    role: 'student',
    rfid_uid: '',
    image: null,
  });
  const [imagePreview, setImagePreview] = useState(null);
  const [imageFile, setImageFile] = useState(null);
  const [rfidRegisterListening, setRfidRegisterListening] = useState(false);
  const [registerError, setRegisterError] = useState('');
  const [departments, setDepartments] = useState([
    {id: 1, name: 'CSP'},
    {id: 2, name: 'AP'},
    {id: 3, name: 'BAP'},
    {id: 4, name: 'NP'},
    {id: 5, name: 'TEP'},
    {id: 6, name: 'ETP'},
    {id: 7, name: 'CJEEP'},
    {id: 8, name: 'THMP'}
  ]);
  const registerRfidWsRef = useRef(null);

  // Phone-based registration session
  const [regSessionId, setRegSessionId] = useState(null);
  const [regPhoneUrl, setRegPhoneUrl] = useState(null);
  const [regSessionStatus, setRegSessionStatus] = useState('idle'); // idle, pending, scanned, error
  const [regPollingInterval, setRegPollingInterval] = useState(null);

  const openRegisterModal = async () => {
    const generatedId = Math.floor(10000000000 + Math.random() * 90000000000).toString();
    setRegisterForm(prev => ({ ...prev, id_no: generatedId }));
    
    try {
      const response = await fetch('http://localhost:8000/get_departments');
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      
      const data = await response.json();
      
      if (data.success && data.departments && data.departments.length > 0) {
        setDepartments(data.departments);
      } else {
        // Fallback: set default departments
        setDepartments([
          {id: 1, name: 'CSP'},
          {id: 2, name: 'AP'},
          {id: 3, name: 'BAP'},
          {id: 4, name: 'NP'},
          {id: 5, name: 'TEP'},
          {id: 6, name: 'ETP'},
          {id: 7, name: 'CJEEP'},
          {id: 8, name: 'THMP'}
        ]);
      }
    } catch (error) {
      // Fallback: set default departments
      setDepartments([
        {id: 1, name: 'CSP'},
        {id: 2, name: 'AP'},
        {id: 3, name: 'BAP'},
        {id: 4, name: 'NP'},
        {id: 5, name: 'TEP'},
        {id: 6, name: 'ETP'},
        {id: 7, name: 'CJEEP'},
        {id: 8, name: 'THMP'}
      ]);
    }
    
    setRegisterModalOpen(true);
  };
  const closeRegisterModal = () => {
    setRegisterModalOpen(false);
    setRegisterForm({ full_name: '', id_no: '', department: '', role: 'student', rfid_uid: '', image: null });
    setImagePreview(null);
    setImageFile(null);
    setRegisterError('');
    setRfidRegisterListening(false);
    if (registerRfidWsRef.current) {
      registerRfidWsRef.current.close();
      registerRfidWsRef.current = null;
    }
    // Clear registration session
    if (regPollingInterval) {
      clearInterval(regPollingInterval);
      setRegPollingInterval(null);
    }
    setRegSessionId(null);
    setRegPhoneUrl(null);
    setRegSessionStatus('idle');
  };

  // Phone-based listener registration (replaces RFID WebSocket)
  const handleStartRFIDRegistration = async () => {
    setRegisterError('');
    setRfidRegisterListening(true);
    
    try {
      // Start phone waiter (no session expiration!)
      const response = await fetch('http://localhost:8000/phone-waiter/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
      });
      
      const data = await response.json();
      
      if (!data.success) {
        setRegisterError(data.message || 'Failed to start phone waiter');
        setRfidRegisterListening(false);
        return;
      }
      
      const waiterId = data.waiter_id;
      const phoneUrl = data.phone_url; // Fixed URL, always ready!
      
      // Show phone URL to user (no expiration!)
      setRegisterError(
        <div>
          <div>📱 Phone URL (always ready): <a href={phoneUrl} target="_blank" rel="noreferrer">{phoneUrl}</a></div>
          <div style={{fontSize: '12px', marginTop: '5px', color: '#28a745'}}>
            ✅ Waiting for phone input... (no timeout)
          </div>
        </div>
      );
      
      // Start polling for phone submission (no auto-stop!)
      const pollInterval = setInterval(async () => {
        try {
          const statusRes = await fetch(`http://localhost:8000/phone-waiter/${waiterId}`);
          const statusData = await statusRes.json();
          
          if (!statusData.exists) {
            clearInterval(pollInterval);
            setRfidRegisterListening(false);
            setRegisterError('Waiter stopped. Please try again.');
            return;
          }
          
          if (statusData.status === 'received' && statusData.received_id) {
            clearInterval(pollInterval);
            
            // Check if ID is already assigned
            try {
              const checkRes = await fetch(`http://localhost:8000/users/by-rfid/${statusData.received_id}`);
              const checkData = await checkRes.json();
              
              if (checkData.success && checkData.user) {
                setRegisterError('This ID is already assigned to another user.');
                setRfidRegisterListening(false);
                return;
              }
            } catch (err) {
              // Continue if check fails
            }
            
            // Success - set the RFID UID
            setRegisterForm((f) => ({ ...f, rfid_uid: statusData.received_id }));
            setRfidRegisterListening(false);
            setRegisterError('');
          }
        } catch (error) {
          console.error('Polling error:', error);
        }
      }, 2000); // Poll every 2 seconds
      
      // Store interval so we can clear it on modal close
      window.currentPhonePollInterval = pollInterval;
      
    } catch (error) {
      console.error('Phone waiter error:', error);
      setRegisterError('Failed to start phone waiter. Please try again.');
      setRfidRegisterListening(false);
    }
  };

  // NEW: Phone-based ID scanning registration (original flow - dashboard initiates)
  const handleStartPhoneRegistration = async () => {
    setRegisterError('');
    
    // Validate form first
    if (!registerForm.full_name || !registerForm.id_no || !registerForm.department) {
      setRegisterError('Please fill in Name, ID Number, and Department first.');
      return;
    }
    
    setRegSessionStatus('pending');
    
    try {
      // Create registration session
      const response = await fetch('http://localhost:8000/register/create-session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          full_name: registerForm.full_name,
          id_no: registerForm.id_no,
          department: registerForm.department,
          role: registerForm.role
        })
      });
      
      const data = await response.json();
      
      if (!data.success) {
        setRegisterError(data.message || 'Failed to create registration session');
        setRegSessionStatus('error');
        return;
      }
      
      setRegSessionId(data.session_id);
      setRegPhoneUrl(data.phone_scan_url);
      
      // Start polling for scan status
      startRegistrationPolling(data.session_id);
      
    } catch (error) {
      console.error('Phone registration error:', error);
      setRegisterError('Failed to start phone registration. Please try again.');
      setRegSessionStatus('error');
    }
  };
  
  const startRegistrationPolling = (sessionId) => {
    // Poll every 2 seconds
    const interval = setInterval(async () => {
      try {
        const response = await fetch(`http://localhost:8000/register/session/${sessionId}`);
        const data = await response.json();
        
        if (!data.exists) {
          clearInterval(interval);
          setRegPollingInterval(null);
          setRegisterError('Session expired or not found');
          setRegSessionStatus('error');
          return;
        }
        
        if (data.status === 'scanned') {
          // ID was scanned successfully
          clearInterval(interval);
          setRegPollingInterval(null);
          setRegSessionStatus('scanned');
          setRegisterError('');
          // Store a placeholder - actual ID is stored server-side
          setRegisterForm(f => ({ ...f, rfid_uid: `SCANNED_${sessionId.substring(0, 8)}` }));
        } else if (data.status === 'expired') {
          clearInterval(interval);
          setRegPollingInterval(null);
          setRegisterError('Registration session expired. Please try again.');
          setRegSessionStatus('error');
        }
        
      } catch (error) {
        console.error('Polling error:', error);
      }
    }, 2000);
    
    setRegPollingInterval(interval);
    
    // Auto-stop polling after 70 seconds (slightly longer than 60s timeout)
    setTimeout(() => {
      clearInterval(interval);
      setRegPollingInterval(null);
    }, 70000);
  };
  
  const cancelPhoneRegistration = () => {
    if (regPollingInterval) {
      clearInterval(regPollingInterval);
      setRegPollingInterval(null);
    }
    setRegSessionId(null);
    setRegPhoneUrl(null);
    setRegSessionStatus('idle');
    setRegisterForm(f => ({ ...f, rfid_uid: '' }));
    setRegisterError('');
  };

  const handleRegisterInput = (e) => {
    const { name, value } = e.target;
    setRegisterForm(form => ({ ...form, [name]: value }));
  };

  const handleImageUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImageFile(file);
      setRegisterForm(form => ({ ...form, image: file }));
      const reader = new FileReader();
      reader.onload = (e) => setImagePreview(e.target.result);
      reader.readAsDataURL(file);
    }
  };

  const removeImage = () => {
    setImageFile(null);
    setImagePreview(null);
    setRegisterForm(form => ({ ...form, image: null }));
  };

  const submitRegisterForm = async (e) => {
    e.preventDefault();
    setRegisterError('');
    
    // Debug: Log current form state
    console.log('Form state:', registerForm);
    
    // Detailed validation with specific error messages
    const missingFields = [];
    if (!registerForm.full_name || registerForm.full_name.trim() === '') missingFields.push('Name');
    if (!registerForm.id_no || registerForm.id_no.trim() === '') missingFields.push('ID Number');
    if (!registerForm.department || registerForm.department.trim() === '') missingFields.push('Department');
    if (!registerForm.role || registerForm.role.trim() === '') missingFields.push('Role');
    if (!registerForm.rfid_uid || registerForm.rfid_uid.trim() === '') missingFields.push('RFID Card (click Assign RFID Card)');
    
    if (missingFields.length > 0) {
      setRegisterError(`Missing: ${missingFields.join(', ')}`);
      return;
    }
    if (!registerForm.image) {
      setRegisterError('Please upload a photo of the user.');
      return;
    }
    try {
      const formData = new FormData();
      formData.append('full_name', registerForm.full_name);
      formData.append('id_no', registerForm.id_no);
      formData.append('department', registerForm.department);
      formData.append('role', registerForm.role);
      formData.append('rfid_uid', registerForm.rfid_uid);
      formData.append('image', registerForm.image);

      const res = await fetch('http://localhost:8000/register_user', {
        method: 'POST',
        body: formData,
      });
      const responseData = await res.json();
      
      if (!res.ok || !responseData.success) {
        // Show specific error message from backend
        const errorMsg = responseData.error || 'Registration failed.';
        if (errorMsg.includes('User with this name is already registered')) {
          setRegisterError('This user is already registered in the system. Please use a different name or delete the existing user first.');
        } else if (errorMsg.includes('RFID UID already assigned')) {
          setRegisterError('This RFID card is already assigned. Please use a different card.');
        } else if (errorMsg.includes('Duplicate ID number')) {
          setRegisterError('This ID number is already registered in the system.');
        } else {
          setRegisterError(errorMsg);
        }
        return;
      }
      
      // Success!
      setShowRegistrationSuccess(true);
      closeRegisterModal();
      fetchUsers();
      fetchCurrentStats(); // Ensure the new user counts show up
      
      // Auto-hide notification after 2 seconds
      setTimeout(() => {
        setShowRegistrationSuccess(false);
      }, 2000);
    } catch (e) {
      setRegisterError('Error: ' + e.message);
    }
  };

  // Fetch available users from the database
  useEffect(() => {
    fetchUsers();
    fetchCurrentStats();
    
    // Set up periodic stats refresh every 30 seconds
    const statsInterval = setInterval(fetchCurrentStats, 30000);
    
    // Check for day change and refresh stats at midnight
    const checkDayChange = () => {
      const now = new Date();
      const currentDate = now.toDateString();
      
      // Refresh stats when date changes (new day)
      if (currentDate !== lastCheckedDateRef.current) {
        console.log('📅 Day changed - refreshing stats to show today\'s data only');
        fetchCurrentStats();
        lastCheckedDateRef.current = currentDate;
      }
    };
    
    // Check every minute for day change
    const dayChangeInterval = setInterval(checkDayChange, 60000); // Check every minute
    
    return () => {
      clearInterval(statsInterval);
      clearInterval(dayChangeInterval);
    };
  }, []);

  // Safety net: Set default departments on mount if empty
  useEffect(() => {
    if (departments.length === 0) {
      setDepartments([
        {id: 1, name: 'CSP'},
        {id: 2, name: 'AP'},
        {id: 3, name: 'BAP'},
        {id: 4, name: 'NP'},
        {id: 5, name: 'TEP'},
        {id: 6, name: 'ETP'},
        {id: 7, name: 'CJEEP'},
        {id: 8, name: 'THMP'}
      ]);
    }
  }, []);

  // Update local stats when props change.
  // Merge (don't replace) so a partial WebSocket broadcast from the parent
  // can't wipe out fields like `total_exit` / `total_logs` — otherwise the
  // card would briefly flash 0 until the next REST refresh arrives.
  useEffect(() => {
    if (stats) {
      setLocalStats(prev => ({ ...prev, ...stats }));
    }
  }, [stats]);

  const fetchUsers = async () => {
    try {
      // Add timeout to prevent hanging
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 5000); // 5 second timeout
      
      const response = await fetch('http://localhost:8000/get_users', {
        signal: controller.signal
      });
      clearTimeout(timeoutId);
      
      if (response.ok) {
        const userData = await response.json();
        setUsers(userData);
        // Clear any previous errors
        if (error && error.includes('fetch users')) {
          setError(null);
        }
      } else {
        console.error('Failed to fetch users:', response.status);
        setError(`Failed to fetch users from database (HTTP ${response.status})`);
        setTimeout(() => setError(null), 5000);
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        console.error('User fetch timed out');
        setError('Connection timeout - Cannot reach server');
      } else {
        console.error('Error fetching users:', err);
        setError('Error connecting to server - Please ensure backend is running');
      }
      setTimeout(() => setError(null), 5000); // Clear error after 5 seconds
    }
  };

  const fetchCurrentStats = async () => {
    setIsRefreshing(true);
    try {
      // Get today's date in LOCAL timezone (not UTC)
      const now = new Date();
      const year = now.getFullYear();
      const month = String(now.getMonth() + 1).padStart(2, '0');
      const day = String(now.getDate()).padStart(2, '0');
      const today = `${year}-${month}-${day}`;
      
      
      // Add timeout to prevent hanging requests
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 10000); // 10 second timeout
      
      try {
        let response = await fetch(`http://localhost:8000/get_attendance_stats?date=${today}`, {
          signal: controller.signal
        });
        clearTimeout(timeoutId);
        
        if (response.ok) {
          const todayStats = await response.json();
          
          // Always use today's stats (even if zero) - analytics reset daily
          setLocalStats(todayStats);
          if (onStatsUpdate) {
            onStatsUpdate(todayStats);
          }
        } else {
          // Don't show error to user if we have cached stats
          if (!localStats || localStats.total_entries === undefined) {
            setError(`Server error: Unable to fetch stats (HTTP ${response.status})`);
            setTimeout(() => setError(null), 5000); // Clear error after 5 seconds
          }
        }
      } catch (fetchError) {
        clearTimeout(timeoutId);
        if (fetchError.name === 'AbortError') {
          setError('Connection timeout - Please check if backend server is running');
          setTimeout(() => setError(null), 5000);
        } else {
          throw fetchError; // Re-throw to outer catch
        }
      }
    } catch (err) {
      // Only show error if we don't have any stats yet
      if (!localStats || localStats.total_entries === undefined) {
        if (err.message.includes('fetch')) {
          setError('Cannot connect to server - Please ensure backend is running on http://localhost:8000');
        } else {
          setError('Error loading statistics - Will retry automatically');
        }
        setTimeout(() => setError(null), 5000); // Clear error after 5 seconds
      }
    } finally {
      setIsRefreshing(false);
    }
  };

  // RFID Integration Functions
  const handleRFIDDetected = async (rfidData) => {
    setRfidDetected(rfidData.rfid_uid);
    setRfidUser(rfidData.user);

    // ── GUARD / ADMIN CARD ──────────────────────────────────────────────
    // The backend has already activated Visitor Mode and broadcast it over
    // the WebSocket (handled by Dashboard.js → setVisitorMode). Here we
    // just give the operator quick on-screen feedback and reset the
    // scanner so the guard can register visitors right away. Crucially we
    // must NOT fall through to the "unauthorized" branch below, which
    // would log this card as a failed scan.
    if (rfidData && rfidData.is_guard === true) {
      const guardName = rfidData.guard?.guard_name || 'Security Guard';
      updateCameraStatus(
        `Visitor Mode activated by ${guardName}`,
        'visitor'
      );
      // Clear any leftover face-scan state so the visitor flow starts clean.
      setTimeout(() => {
        setTestResult(null);
        setRfidDetected(null);
        setRfidUser(null);
        window.faceRecognitionResult = null;
        setFaceScanned(false);
        setScannedUserName('');
        if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
          const video = cameraWindowRef.current.document.getElementById('cameraVideo');
          if (video) startContinuousFaceRecognition(video);
        }
      }, SCAN_RESTART_DELAY_MS);
      return;
    }

    // ── UNAUTHORIZED / UNKNOWN CARD ─────────────────────────────────────
    // The scanner bubbles up cards whose UID isn't registered so the UI can
    // clearly say "this specific ID was rejected" instead of silently
    // falling back to whichever face was just recognized. We:
    //   1. Log a failed scan with the actual scanned UID.
    //   2. Render a MISMATCH card that DISPLAYS the scanned UID.
    if (rfidData && (rfidData.unauthorized === true || rfidData.user === null)) {
      try {
        await fetch('http://localhost:8000/log_failed_scan', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            scanned_id: rfidData.rfid_uid,
            failure_type: 'ID Not Found',
            failure_reason: `Unauthorized RFID: ${rfidData.rfid_uid}`,
          }),
        });
      } catch (e) {
        console.error('Failed to log unauthorized RFID:', e);
      }

      setTestResult({
        status: 'UNAUTHORIZED_ID',
        isRFIDMode: true,
        rfid_uid: rfidData.rfid_uid,
        scanned_id: rfidData.rfid_uid,
      });
      
      // Show unauthorized card immediately
      addToResultQueue({
        full_name: 'UNAUTHORIZED',
        id_no: rfidData.rfid_uid || 'Unknown',
        department: 'ID NOT REGISTERED',
        status: 'UNAUTHORIZED_ID',
        failure_reason: `RFID card ${rfidData.rfid_uid} is not registered`,
        image_path: '/static/images/urioslogo.jpg',
        log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
      });

      updateCameraStatus(
        `UNAUTHORIZED ID — card ${rfidData.rfid_uid} is not registered`,
        'error'
      );

      setTimeout(() => { fetchCurrentStats(); }, 100);

      // Reset ephemeral state + restart scanner quickly — the card stays
      // in the queue independently for SCAN_RESULT_DISPLAY_MS.
      setTimeout(() => {
        setTestResult(null);
        setRfidDetected(null);
        setRfidUser(null);
        window.faceRecognitionResult = null;
        setFaceScanned(false);
        setScannedUserName('');
        updateCameraStatus('Ready for next person - Show your face to the camera');
        if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
          const video = cameraWindowRef.current.document.getElementById('cameraVideo');
          if (video) startContinuousFaceRecognition(video);
        }
      }, SCAN_RESTART_DELAY_MS);

      return;
    }

    // Get the stored face recognition result
    const faceResult = window.faceRecognitionResult;
    
    if (!faceResult) {
      updateCameraStatus('Please show your face first, then scan ID', 'error');
      return;
    }
    
    if (rfidData.user && faceResult && faceResult.user) {
      if (faceResult.user.id_no === rfidData.user.id_no) {
        
        if (faceTimeoutRef.current) {
          clearTimeout(faceTimeoutRef.current);
          faceTimeoutRef.current = null;
        }
        
        try {
          updateCameraStatus('Logging attendance...', 'waiting');
          
          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const video = cameraWindowRef.current.document.getElementById('cameraVideo');
            if (video) {
              const canvas = document.createElement('canvas');
              canvas.width = video.videoWidth;
              canvas.height = video.videoHeight;
              const ctx = canvas.getContext('2d');
              ctx.drawImage(video, 0, 0);
              
              canvas.toBlob(async (blob) => {
                const formData = new FormData();
                formData.append('image', blob, 'id_verification.jpg');
                formData.append('id_no', rfidData.user.id_no);
                
                const response = await fetch('http://localhost:8000/verify_face_first', {
                  method: 'POST',
                  body: formData,
                });
                
                const verificationResult = await response.json();
                
                // CHECK backend response - only show SUCCESS if backend confirms
                if (verificationResult.status === 'MISMATCH_WARNING') {
                  // Backend detected mismatch during re-verification.
                  // We attach `scanned_id` so the UI prominently shows the
                  // ID that was actually tapped (not the recognized face's).
                  setTestResult({
                    status: 'MISMATCH_WARNING',
                    user: rfidData.user,
                    recognized_user: verificationResult.recognized_user || faceResult.user,
                    scanned_user: rfidData.user,
                    scanned_id: rfidData.user.id_no,
                    rfid_uid: rfidData.rfid_uid,
                    isRFIDMode: true
                  });
                  
                  updateCameraStatus('MISMATCH - Face and ID do not match!', 'error');
                  
                  setTimeout(() => {
                    fetchCurrentStats();
                  }, 100);
                  
                  // Quick reset — card lingers in the queue independently.
                  setTimeout(() => {
                    setTestResult(null);
                    setRfidDetected(null);
                    setRfidUser(null);
                    setFaceScanned(false);
                    setScannedUserName('');
                    window.faceRecognitionResult = null;
                    updateCameraStatus('Ready for next person - Show your face to the camera');

                    if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
                      const v = cameraWindowRef.current.document.getElementById('cameraVideo');
                      if (v) startContinuousFaceRecognition(v);
                    }
                  }, SCAN_RESTART_DELAY_MS);
                  
                  // Quick restart so the next user can scan immediately.
                  // The success card stays in the queue for the full display
                  // window on its own.
                  setTimeout(() => {
                    setTestResult(null);
                    setRfidDetected(null);
                    setRfidUser(null);
                    setFaceScanned(false);
                    setScannedUserName('');
                    window.faceRecognitionResult = null;
                    updateCameraStatus('Ready for next person - Show your face to the camera');
                    if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
                      const v = cameraWindowRef.current.document.getElementById('cameraVideo');
                      if (v) startContinuousFaceRecognition(v);
                    }
                  }, SCAN_RESTART_DELAY_MS);
                }
              }, 'image/jpeg');
            }
          }
        } catch (error) {
          updateCameraStatus('Error logging attendance', 'error');
        }
        
        // Fallback timer: runs if toBlob / camera was unavailable.
        // Clears state and restarts recognition in case the inner timer didn't run.
        // Uses recognitionRestartTimerRef dedup so it won't double-restart if inner timer ran.
        setTimeout(() => {
          setTestResult(null);
          setRfidDetected(null);
          setRfidUser(null);
          window.faceRecognitionResult = null;
          setFaceScanned(false);
          setScannedUserName('');

          updateCameraStatus('Ready for next person - Show your face to the camera');

          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const video = cameraWindowRef.current.document.getElementById('cameraVideo');
            if (video) {
              startContinuousFaceRecognition(video);
            }
          }
        }, SCAN_RESTART_DELAY_MS);
      } else {
        
        if (faceTimeoutRef.current) {
          clearTimeout(faceTimeoutRef.current);
          faceTimeoutRef.current = null;
        }
        
        try {
          await fetch('http://localhost:8000/log_failed_scan', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({
              scanned_id: rfidData.user.id_no,
              failure_type: 'Face Mismatch',
              failure_reason: `Face Mismatch - ID Used: ${rfidData.user.id_no}`
            })
          });
        } catch (error) {
        }
        
        setTestResult({
          status: 'MISMATCH_WARNING',
          user: rfidData.user, // Show ID card user info
          recognized_user: faceResult.user, // Store face for error message
          scanned_user: rfidData.user,
          // Include the actual scanned/tapped ID so the failure card can
          // display "ID Used: <id_no>" instead of a generic "Unknown".
          scanned_id: rfidData.user.id_no,
          rfid_uid: rfidData.rfid_uid,
          isRFIDMode: true
        });
        
        // Show mismatch card immediately
        addToResultQueue({
          full_name: rfidData.user?.full_name || 'MISMATCH',
          id_no: rfidData.user?.id_no || 'Unknown',
          department: rfidData.user?.department || 'FACE MISMATCH',
          status: 'MISMATCH',
          failure_reason: `Face mismatch - Scanned ID: ${rfidData.user?.id_no}`,
          image_path: rfidData.user?.image_path || '/static/images/urioslogo.jpg',
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        });
        
        updateCameraStatus('MISMATCH - Face and ID do not match!', 'error');
        
        setTimeout(() => {
          fetchCurrentStats();
        }, 100);
        
        // Quick restart — failed card stays in the queue independently.
        setTimeout(() => {
          setTestResult(null);
          setRfidDetected(null);
          setRfidUser(null);
          window.faceRecognitionResult = null;
          setFaceScanned(false);
          setScannedUserName('');

          updateCameraStatus('Ready for next person - Show your face to the camera');

          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const video = cameraWindowRef.current.document.getElementById('cameraVideo');
            if (video) {
              startContinuousFaceRecognition(video);
            }
          }
        }, SCAN_RESTART_DELAY_MS);
      }
    } else {
      updateCameraStatus('Error - Please try again', 'error');
    }
  };

  const handleRFIDError = (error) => {
    setError(`RFID Scanner Error: ${error}`);
  };

  const handleStopRFIDScanning = () => {
    
    if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
      cameraWindowRef.current.close();
      cameraWindowRef.current = null;
    }
    
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    
    if (faceTimeoutRef.current) {
      clearTimeout(faceTimeoutRef.current);
      faceTimeoutRef.current = null;
    }
    
    if (captureIntervalRef.current) {
      clearInterval(captureIntervalRef.current);
      captureIntervalRef.current = null;
    }

    // Cancel any pending recognition restart timer
    if (recognitionRestartTimerRef.current) {
      clearTimeout(recognitionRestartTimerRef.current);
      recognitionRestartTimerRef.current = null;
    }

    // Reset concurrency guard so next session starts clean
    isRecognizingRef.current = false;
    
    setIsCapturing(false);
    setTestResult(null);
    setRfidDetected(null);
    setRfidUser(null);
    setFaceScanned(false);
    setScannedUserName('');
    setError(null);
    
    // Clear stored face recognition result
    window.faceRecognitionResult = null;
    
    console.log('✅ Camera closed and system reset - Ready to start again');
  };

  const handleStartRFIDScanning = async () => {
    console.log('🎥 Opening camera for FACE-FIRST recognition...');
    console.log('📋 Flow: 1. Face Recognition → 2. RFID Confirmation');
    try {
      // CRITICAL FIX: Clear ALL previous states before starting
      setError(null);
      setTestResult(null);
      
      // Check camera API availability
      if (!navigator.mediaDevices) {
        throw new Error('Camera access blocked. Use localhost or HTTPS for camera features.');
      }
      
      // Get available camera devices
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter(device => device.kind === 'videoinput');
      console.log('Available cameras:', videoDevices.map(d => ({ label: d.label, deviceId: d.deviceId })));
      
      let stream;
      if (videoDevices.length > 0) {
        console.log('Using external camera (first device) for frontend');
        try {
          stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
              width: 640, 
              height: 480,
              deviceId: { exact: videoDevices[0].deviceId } // Force use of first camera (external)
            } 
          });
        } catch (error) {
          console.log('Failed to use first camera, falling back to default:', error);
          stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
              width: 640, 
              height: 480
            } 
          });
        }
      } else {
        console.log('No cameras available');
        throw new Error('No cameras found');
      }
      
      console.log('Camera access granted for RFID preview');
      
      // Open camera in separate window (preview mode)
      const cameraWindow = window.open('', 'cameraWindow', 'width=520,height=580,resizable=yes,scrollbars=no');
      
      if (!cameraWindow) {
        throw new Error('Popup blocked. Please allow popups for this site.');
      }

      // Store window reference
      cameraWindowRef.current = cameraWindow;
      setIsCapturing(true);
      streamRef.current = stream;
      
      // Create camera window content (preview mode)
      cameraWindow.document.write(`
        <!DOCTYPE html>
        <html>
        <head>
          <title>Live View</title>
          <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
          <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { 
              font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; 
              margin: 0; 
              padding: 0; 
              background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
              min-height: 100vh;
              display: flex;
              align-items: center;
              justify-content: center;
            }
            .container {
              width: 100%;
              max-width: 480px;
              margin: 16px;
            }
            .card {
              background: rgba(255, 255, 255, 0.05);
              backdrop-filter: blur(20px);
              border: 1px solid rgba(255, 255, 255, 0.1);
              border-radius: 20px;
              padding: 24px;
              text-align: center;
            }
            .header {
              display: flex;
              align-items: center;
              justify-content: center;
              gap: 10px;
              margin-bottom: 20px;
            }
            .header-icon {
              width: 36px;
              height: 36px;
              background: linear-gradient(135deg, #3b82f6, #8b5cf6);
              border-radius: 10px;
              display: flex;
              align-items: center;
              justify-content: center;
              font-size: 18px;
            }
            .header h3 {
              color: #f1f5f9;
              font-size: 16px;
              font-weight: 600;
              letter-spacing: -0.3px;
            }
            .video-wrapper {
              position: relative;
              border-radius: 14px;
              overflow: hidden;
              margin-bottom: 16px;
              border: 2px solid rgba(59, 130, 246, 0.3);
              box-shadow: 0 0 30px rgba(59, 130, 246, 0.1);
            }
            .video-wrapper::before {
              content: '';
              position: absolute;
              top: 0; left: 0; right: 0; bottom: 0;
              border-radius: 12px;
              border: 2px solid transparent;
              background: linear-gradient(135deg, rgba(59,130,246,0.4), rgba(139,92,246,0.4)) border-box;
              -webkit-mask: linear-gradient(#fff 0 0) padding-box, linear-gradient(#fff 0 0);
              -webkit-mask-composite: xor;
              mask-composite: exclude;
              pointer-events: none;
              z-index: 2;
            }
            .scan-line {
              position: absolute;
              top: 0;
              left: 0;
              right: 0;
              height: 3px;
              background: linear-gradient(90deg, transparent, #3b82f6, transparent);
              z-index: 3;
              animation: scanLine 2.5s ease-in-out infinite;
            }
            @keyframes scanLine {
              0% { top: 0; opacity: 0; }
              10% { opacity: 1; }
              90% { opacity: 1; }
              100% { top: 100%; opacity: 0; }
            }
            .corner-bracket {
              position: absolute;
              width: 24px;
              height: 24px;
              z-index: 3;
            }
            .corner-bracket::before, .corner-bracket::after {
              content: '';
              position: absolute;
              background: #3b82f6;
              border-radius: 2px;
            }
            .corner-bracket.tl { top: 8px; left: 8px; }
            .corner-bracket.tr { top: 8px; right: 8px; }
            .corner-bracket.bl { bottom: 8px; left: 8px; }
            .corner-bracket.br { bottom: 8px; right: 8px; }
            .corner-bracket.tl::before, .corner-bracket.bl::before { left: 0; width: 24px; height: 3px; }
            .corner-bracket.tr::before, .corner-bracket.br::before { right: 0; width: 24px; height: 3px; }
            .corner-bracket.tl::after, .corner-bracket.tr::after { top: 0; width: 3px; height: 24px; }
            .corner-bracket.bl::after, .corner-bracket.br::after { bottom: 0; width: 3px; height: 24px; }
            .corner-bracket.tl::before { left: 0; }
            .corner-bracket.tl::after { left: 0; }
            .corner-bracket.tr::before { right: 0; }
            .corner-bracket.tr::after { right: 0; }
            .corner-bracket.bl::before { left: 0; }
            .corner-bracket.bl::after { left: 0; }
            .corner-bracket.br::before { right: 0; }
            .corner-bracket.br::after { right: 0; }
            video {
              width: 100%;
              height: auto;
              display: block;
              border-radius: 12px;
            }
            .live-badge {
              position: absolute;
              top: 12px;
              left: 12px;
              background: rgba(239, 68, 68, 0.9);
              color: white;
              font-size: 11px;
              font-weight: 600;
              padding: 4px 10px;
              border-radius: 20px;
              display: flex;
              align-items: center;
              gap: 5px;
              z-index: 4;
              letter-spacing: 0.5px;
            }
            .live-dot {
              width: 6px;
              height: 6px;
              background: white;
              border-radius: 50%;
              animation: pulse 1.5s ease-in-out infinite;
            }
            @keyframes pulse {
              0%, 100% { opacity: 1; }
              50% { opacity: 0.3; }
            }
            .status {
              margin: 0 0 16px 0;
              padding: 12px 16px;
              border-radius: 12px;
              background: rgba(59, 130, 246, 0.1);
              border: 1px solid rgba(59, 130, 246, 0.2);
              color: #93c5fd;
              font-size: 13px;
              font-weight: 500;
              transition: all 0.3s ease;
            }
            .status p {
              margin: 0;
            }
            .status.waiting {
              background: rgba(234, 179, 8, 0.1);
              border-color: rgba(234, 179, 8, 0.25);
              color: #fde047;
            }
            .status.success {
              background: rgba(34, 197, 94, 0.15);
              border-color: rgba(34, 197, 94, 0.3);
              color: #4ade80;
            }
            .status.error {
              background: rgba(239, 68, 68, 0.1);
              border-color: rgba(239, 68, 68, 0.25);
              color: #fca5a5;
            }
            .status.visitor {
              background: rgba(245, 158, 11, 0.12);
              border-color: rgba(245, 158, 11, 0.35);
              color: #fde68a;
            }
            .btn-close {
              background: rgba(239, 68, 68, 0.15);
              color: #fca5a5;
              border: 1px solid rgba(239, 68, 68, 0.25);
              padding: 10px 28px;
              border-radius: 10px;
              cursor: pointer;
              font-size: 13px;
              font-weight: 600;
              font-family: inherit;
              transition: all 0.2s ease;
              letter-spacing: 0.3px;
            }
            .btn-close:hover {
              background: rgba(239, 68, 68, 0.25);
              border-color: rgba(239, 68, 68, 0.4);
              color: #fecaca;
              transform: translateY(-1px);
            }
            .footer {
              margin-top: 16px;
              font-size: 11px;
              color: rgba(148, 163, 184, 0.6);
              letter-spacing: 0.3px;
            }
            /* ── Visitor Mode Overlay ────────────────────────────────── */
            #visitor-mode-overlay {
              display: none;
              position: absolute;
              top: 0; left: 0; right: 0; bottom: 0;
              z-index: 10;
              background: rgba(0, 0, 0, 0.75);
              border-radius: 12px;
              flex-direction: column;
              align-items: center;
              justify-content: center;
              gap: 10px;
            }
            #visitor-mode-overlay .vm-badge {
              background: linear-gradient(135deg, #f59e0b, #d97706);
              color: white;
              font-size: 13px;
              font-weight: 700;
              padding: 6px 18px;
              border-radius: 20px;
              letter-spacing: 1px;
              text-transform: uppercase;
            }
            #visitor-mode-overlay .vm-msg {
              color: #fde68a;
              font-size: 14px;
              font-weight: 500;
              text-align: center;
              padding: 0 16px;
            }
            #visitor-mode-overlay .vm-countdown {
              color: rgba(253, 230, 138, 0.7);
              font-size: 12px;
            }
          </style>
        </head>
        <body>
          <div class="container">
            <div class="card">
              <div class="header">
                <div class="header-icon"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg></div>
                <h3>Live View Please Look at The Camera</h3>
              </div>
              <div class="video-wrapper" style="position:relative;">
                <div class="scan-line"></div>
                <div class="corner-bracket tl"></div>
                <div class="corner-bracket tr"></div>
                <div class="corner-bracket bl"></div>
                <div class="corner-bracket br"></div>
                <div class="live-badge"><div class="live-dot"></div>LIVE</div>
                <video id="cameraVideo" autoplay playsInline muted></video>
                <!-- Visitor mode overlay (shown when guard card tapped) -->
                <div id="visitor-mode-overlay">
                  <div class="vm-badge">Visitor Registration Mode</div>
                  <div class="vm-msg">Please look directly at the camera</div>
                  <div class="vm-countdown">Capturing in 3 seconds...</div>
                </div>
              </div>
              <!-- Hidden canvas used to grab visitor face frame -->
              <canvas id="visitorCanvas" style="display:none;"></canvas>
              <div class="status">
                <p>Recognizing face... Please look at the camera</p>
              </div>
              <button id="closeBtn" class="btn-close">Close Scanner</button>
              <div class="footer">Secure Face Recognition System</div>
            </div>
          </div>
        </body>
        </html>
      `);
      
      cameraWindow.document.close();
      
      cameraWindow.onload = () => {
        const video = cameraWindow.document.getElementById('cameraVideo');
        const closeBtn = cameraWindow.document.getElementById('closeBtn');
        
        video.srcObject = stream;
        
        closeBtn.onclick = () => {
          stopCamera();
          cameraWindow.close();
        };
        
        cameraWindow.onbeforeunload = () => {
          stopCamera();
        };
        
        // FACE-FIRST: Start continuous face recognition immediately
        console.log('🚀 Starting continuous face recognition...');
        startContinuousFaceRecognition(video);
      };
      
      setIsLoading(false);
      
    } catch (error) {
      console.error('Camera preview error:', error);
      setIsLoading(false);
      
      if (error.name === 'NotAllowedError') {
        setError('Camera permission denied. Please allow camera access and try again.');
      } else if (error.name === 'NotFoundError') {
        setError('No camera found. Please connect a camera and try again.');
      } else if (error.name === 'NotSupportedError') {
        setError('Camera not supported in this browser. Please try a different browser.');
      } else {
        setError(`Camera error: ${error.message}`);
      }
    }
  };

  const startCameraForRFIDUser = async (user) => {
    try {
      setError(null);
      setIsLoading(true);
      
      // Clear any existing test result
      setTestResult(null);

      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { 
          width: 640, 
          height: 480,
          facingMode: 'user'
        } 
      });
      
      console.log('Camera access granted for RFID user:', user.full_name);
      
      // Open camera in separate window
      const cameraWindow = window.open('', 'cameraWindow', 'width=500,height=450,resizable=yes,scrollbars=no');
      
      if (!cameraWindow) {
        throw new Error('Popup blocked. Please allow popups for this site.');
      }

      // Store window reference
      cameraWindowRef.current = cameraWindow;
      setIsCapturing(true);
      streamRef.current = stream;
      
      // Create camera window content
      cameraWindow.document.write(`
        <!DOCTYPE html>
        <html>
        <head>
          <title>RFID + Face Recognition - ${user.full_name}</title>
          <style>
            body { 
              font-family: Arial, sans-serif; 
              margin: 0; 
              padding: 20px; 
              background: #f5f5f5;
              text-align: center;
            }
            .camera-container {
              background: white;
              border-radius: 10px;
              padding: 20px;
              box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h2 { color: #0A2647; margin-bottom: 15px; }
            video { 
              width: 400px; 
              height: 300px; 
              border-radius: 8px; 
              border: 2px solid #ddd; 
            }
            .controls { margin-top: 15px; }
            .btn-danger { 
              background: #dc3545; 
              color: white; 
              border: none; 
              padding: 10px 20px; 
              border-radius: 5px; 
              cursor: pointer; 
              font-size: 14px;
            }
            .btn-danger:hover { background: #c82333; }
            .status { 
              margin-top: 15px; 
              padding: 10px; 
              background: #d4edda; 
              color: #155724; 
              border-radius: 5px; 
            }
            .user-info {
              background: #e3f2fd;
              padding: 10px;
              border-radius: 5px;
              margin-bottom: 15px;
              color: #0A2647;
            }
          </style>
        </head>
        <body>
          <div class="camera-container">
            <h2>🎥 RFID + Face Recognition</h2>
            <div class="user-info">
              <strong>User:</strong> ${user.full_name}<br>
              <strong>ID:</strong> ${user.id_no}<br>
              <strong>Role:</strong> ${user.role}<br>
              <strong>RFID:</strong> ${rfidDetected}
            </div>
            <video id="cameraVideo" autoplay playsInline muted></video>
            <div class="controls">
              <button id="closeBtn" class="btn-danger">❌ Close</button>
            </div>
            <div class="status">
              <p>✅ Camera is active - Single capture in 2 seconds</p>
            </div>
          </div>
        </body>
        </html>
      `);
      
      cameraWindow.document.close();
      
      cameraWindow.onload = () => {
        const video = cameraWindow.document.getElementById('cameraVideo');
        const closeBtn = cameraWindow.document.getElementById('closeBtn');
        
        video.srcObject = stream;
        
        closeBtn.onclick = () => {
          stopCamera();
          cameraWindow.close();
        };
        
        cameraWindow.onbeforeunload = () => {
          stopCamera();
        };
        
        // Start auto-capture for RFID user
        startAutoCaptureForRFID(user);
      };
      
      setIsLoading(false);
      
    } catch (error) {
      console.error('Camera error:', error);
      setIsLoading(false);
      
      if (error.name === 'NotAllowedError') {
        setError('Camera permission denied. Please allow camera access and try again.');
      } else if (error.name === 'NotFoundError') {
        setError('No camera found. Please connect a camera and try again.');
      } else if (error.name === 'NotSupportedError') {
        setError('Camera not supported in this browser. Please try a different browser.');
      } else {
        setError(`Camera error: ${error.message}`);
      }
    }
  };

  const startAutoCaptureForRFID = (user) => {
    if (captureIntervalRef.current) {
      clearInterval(captureIntervalRef.current);
    }

    // Single capture after 2 seconds (give user time to position)
    captureIntervalRef.current = setTimeout(() => {
      const video = cameraWindowRef.current?.document.getElementById('cameraVideo');
      if (video && video.readyState === 4) {
        captureImageFromVideoRFID(video, user);
      }
    }, 2000); // Single capture after 2 seconds
  };

  const captureImageFromVideoRFID = (videoElement, user) => {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;
    
    ctx.drawImage(videoElement, 0, 0);
    
    canvas.toBlob(async (blob) => {
      if (blob) {
        const formData = new FormData();
        formData.append('image', blob, 'capture.jpg');
        formData.append('id_no', user.id_no);
        
        try {
          // UPDATED: Use new face-first verification for faster RFID scanning
          const response = await fetch('http://localhost:8000/verify_face_first', {
            method: 'POST',
            body: formData,
          });
          
          const result = await response.json();
          
          // Format result for RFID user
          const formattedResult = formatRFIDTestResult(result, user);
          setTestResult(formattedResult);
          
          // Release ephemeral RFID/scan state quickly so the next user isn't
          // blocked by a lingering "in progress" flag. The result CARD stays
          // on screen via the result-queue for the full display window.
          if (result.status === 'SUCCESS') {
            setTimeout(() => {
              setIsRFIDMode(false);
              setRfidDetected(null);
              setRfidUser(null);
              setSelectedUserId('');
              setTestResult(null);
              console.log('Cleared result - Ready for next user');
            }, SCAN_RESTART_DELAY_MS);
          } else {
            setTimeout(() => {
              setTestResult(null);
              console.log('Cleared failed result - Ready for next user');
            }, SCAN_RESTART_DELAY_MS);
          }
          
          // Update stats
          fetchCurrentStats();
          
        } catch (error) {
          console.error('RFID verification error:', error);
          setError('Face verification failed. Please try again.');
        }
      }
    }, 'image/jpeg', 0.8);
  };

  const formatRFIDTestResult = (result, rfidUser) => {
    const currentTime = new Date().toLocaleTimeString();
    
    if (result.status === 'SUCCESS') {
      // Backend returns user data at top level (result.full_name) OR nested (result.user.full_name)
      const userData = result.user || result; // Try nested first, fallback to top level
      
      const formattedResult = {
        status: result.attendance?.action || 'TIME IN', // Use actual attendance action (TIME IN/TIME OUT)
        full_name: userData.full_name || 'Unknown',
        id_no: userData.id_no || 'Unknown',
        department: userData.department || 'Unknown',
        role: userData.role || 'Unknown',
        image_path: userData.image_path || '/static/images/placeholder.jpg',
        log_time: result.attendance?.time || currentTime,
        isRFIDMode: true,
        rfid_uid: rfidDetected,
        id_verified: result.id_verified
      };
        return formattedResult;
    } else if (result.status === 'MISMATCH_WARNING') {
      // Registered card, but the face on camera doesn't match its owner.
      // Show the TAPPED card's identity (not the recognized face) so the
      // operator can see exactly which ID was misused.
      const tappedId = result.scanned_id || rfidUser?.id_no || rfidDetected || 'Unknown';
      return {
        status: 'FAILED',
        full_name: rfidUser?.full_name || 'UNAUTHORIZED',
        id_no: tappedId,
        department: rfidUser?.department || 'ID / FACE MISMATCH',
        role: rfidUser?.role || 'Unknown',
        image_path: rfidUser?.image_path || '/static/images/urioslogo.jpg',
        log_time: currentTime,
        failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
        isRFIDMode: true,
        rfid_uid: rfidDetected,
        scanned_id: tappedId
      };
    } else if (result.status === 'MISMATCH') {
      // Legacy status from old endpoint — same idea: show the tapped card.
      const tappedId = result.scanned_user?.id_no || rfidUser?.id_no || rfidDetected || 'Unknown';
      return {
        status: 'FAILED',
        full_name: result.scanned_user?.full_name || rfidUser?.full_name || 'UNAUTHORIZED',
        id_no: tappedId,
        department: result.scanned_user?.department || rfidUser?.department || 'ID / FACE MISMATCH',
        role: result.scanned_user?.role || rfidUser?.role || 'Unknown',
        image_path: result.scanned_user?.image_path || rfidUser?.image_path || '/static/images/urioslogo.jpg',
        log_time: currentTime,
        failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
        isRFIDMode: true,
        rfid_uid: rfidDetected,
        scanned_id: tappedId
      };
    } else if (result.status === 'UNAUTHORIZED_ID') {
      // Unknown RFID UID — not registered in the database at all.
      const tappedId = result.scanned_id || result.rfid_uid || rfidDetected || 'Unknown';
      return {
        status: 'FAILED',
        full_name: 'UNAUTHORIZED',
        id_no: tappedId,
        department: 'ID NOT REGISTERED',
        role: 'Unknown',
        image_path: '/static/images/urioslogo.jpg',
        log_time: currentTime,
        failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
        isRFIDMode: true,
        rfid_uid: tappedId,
        scanned_id: tappedId
      };
    } else if (result.status === 'FAIL_FACE_NOT_RECOGNIZED') {
      // New status from face-first verification
      return {
        status: 'FAILED',
        full_name: rfidUser.full_name,
        id_no: rfidUser.id_no,
        department: rfidUser.department,
        role: rfidUser.role,
        image_path: rfidUser.image_path,
        log_time: currentTime,
        failure_reason: 'Face Not Recognized',
        isRFIDMode: true,
        rfid_uid: rfidDetected
      };
    } else if (result.status === 'FAIL_SPOOFING_DETECTED') {
      return {
        status: 'FAILED',
        full_name: rfidUser.full_name,
        id_no: rfidUser.id_no,
        department: rfidUser.department,
        role: rfidUser.role,
        image_path: rfidUser.image_path,
        log_time: currentTime,
        failure_reason: 'Spoofing Detected',
        isRFIDMode: true,
        rfid_uid: rfidDetected
      };
    } else if (result.status === 'FAIL_PHONE_DETECTED') {
      // Phone or screen held up to the camera — anti-spoofing block
      updateCameraStatus('Phone / screen detected — please put it down and try again', 'error');
      return {
        status: 'FAILED',
        full_name: rfidUser ? rfidUser.full_name : 'Unknown',
        id_no: rfidUser ? rfidUser.id_no : 'N/A',
        department: rfidUser ? rfidUser.department : 'N/A',
        role: rfidUser ? rfidUser.role : 'N/A',
        image_path: rfidUser ? rfidUser.image_path : null,
        log_time: currentTime,
        failure_reason: 'Phone / Screen Detected',
        isRFIDMode: true,
        rfid_uid: rfidDetected
      };
    } else {
      // Default failure handling
      return {
        status: 'FAILED',
        full_name: rfidUser.full_name,
        id_no: rfidUser.id_no,
        department: rfidUser.department,
        role: rfidUser.role,
        image_path: rfidUser.image_path,
        log_time: currentTime,
        failure_reason: 'Verification Failed',
        isRFIDMode: true,
        rfid_uid: rfidDetected
      };
    }
  };

  // Manual camera functions removed - only RFID-triggered camera is used now
  const startCamera = async () => {
    // This function is no longer used - camera is only triggered by RFID detection
    console.log('Manual camera start disabled - use RFID detection instead');
    return;

    setError(null); // Clear previous errors
    setTestResult(null); // Clear previous test results
    setIsLoading(true);

    try {
      console.log('Requesting camera access...');
      
      // Check if getUserMedia is supported
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Camera not supported in this browser');
      }

      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { 
          width: 640, 
          height: 480,
          facingMode: 'user'
        } 
      });
      
      console.log('Camera access granted, opening separate window...');
      
      // Open camera in separate window
      const cameraWindow = window.open('', 'cameraWindow', 'width=500,height=450,resizable=yes,scrollbars=no');
      
      if (!cameraWindow) {
        throw new Error('Popup blocked. Please allow popups for this site.');
      }

      // Store window reference
      cameraWindowRef.current = cameraWindow;

      // Set capturing state
      setIsCapturing(true);
      streamRef.current = stream;
      
      // Create HTML for the camera window
      cameraWindow.document.write(`
        <!DOCTYPE html>
        <html>
        <head>
          <title>Live Camera - Face Recognition</title>
          <style>
            body { 
              margin: 0; 
              padding: 20px; 
              font-family: Arial, sans-serif; 
              background: #f0f0f0;
              display: flex;
              flex-direction: column;
              align-items: center;
            }
            .camera-container {
              background: white;
              padding: 20px;
              border-radius: 10px;
              box-shadow: 0 2px 10px rgba(0,0,0,0.1);
              text-align: center;
            }
            video { 
              width: 400px; 
              height: 300px; 
              border-radius: 8px;
              border: 2px solid #ddd;
            }
            .controls {
              margin-top: 15px;
              display: flex;
              gap: 10px;
              justify-content: center;
            }
            button {
              padding: 10px 20px;
              border: none;
              border-radius: 5px;
              cursor: pointer;
              font-size: 14px;
            }
            .btn-primary { background: #3b82f6; color: white; }
            .btn-danger { background: #ef4444; color: white; }
            .btn-primary:hover { background: #2563eb; }
            .btn-danger:hover { background: #dc2626; }
            .status {
              margin-top: 10px;
              padding: 10px;
              background: #f8fafc;
              border-radius: 5px;
              border: 1px solid #e2e8f0;
            }
          </style>
        </head>
        <body>
          <div class="camera-container">
            <h2>🎥 Live Camera Feed</h2>
            <video id="cameraVideo" autoplay playsInline muted></video>
            <div class="controls">
              <button id="closeBtn" class="btn-danger">❌ Close</button>
            </div>
            <div class="status">
              <p>✅ Camera is active - Auto-capturing every 3 seconds</p>
            </div>
          </div>
        </body>
        </html>
      `);
      
      cameraWindow.document.close();
      
      // Wait for the window to load
      cameraWindow.onload = () => {
        const video = cameraWindow.document.getElementById('cameraVideo');
        const closeBtn = cameraWindow.document.getElementById('closeBtn');
        
        video.srcObject = stream;
        
        // Handle window close
        closeBtn.onclick = () => {
          stopCamera();
          cameraWindow.close();
        };
        
        // Handle window close event
        cameraWindow.onbeforeunload = () => {
          stopCamera();
        };
        
        // Start auto-capture
        startAutoCapture();
      };
      
    } catch (err) {
      console.error('Camera error details:', err);
      
      let errorMessage = 'Could not access camera. ';
      
      if (err.name === 'NotAllowedError') {
        errorMessage += 'Camera permission denied. Please allow camera access and try again.';
      } else if (err.name === 'NotFoundError') {
        errorMessage += 'No camera found. Please connect a camera and try again.';
      } else if (err.name === 'NotSupportedError') {
        errorMessage += 'Camera not supported. Please use HTTPS or a different browser.';
      } else {
        errorMessage += `Error: ${err.message}`;
      }
      
      setError(errorMessage);
      setIsCapturing(false);
    } finally {
      setIsLoading(false);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (captureIntervalRef.current) {
      clearInterval(captureIntervalRef.current);
      captureIntervalRef.current = null;
    }
    if (cameraWindowRef.current) {
      cameraWindowRef.current = null;
    }
    setIsCapturing(false);
  };

  // Manual capture functions removed - only RFID-triggered capture is used now
  const captureImage = () => {
    console.log('Manual capture disabled - use RFID detection instead');
    return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');

    // Set canvas size to match video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // Draw current video frame to canvas
    context.drawImage(video, 0, 0);

    // Convert canvas to blob
    canvas.toBlob(async (blob) => {
      if (!blob) return;
      await testFaceRecognition(blob);
    }, 'image/jpeg', 0.8);
  };

  const captureImageFromVideo = (videoElement) => {
    if (!videoElement || !selectedUserId) return;

    // Create a temporary canvas
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d');

    // Set canvas size to match video
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;

    // Draw current video frame to canvas
    context.drawImage(videoElement, 0, 0);

    // Convert canvas to blob
    canvas.toBlob(async (blob) => {
      if (!blob) return;
      await testFaceRecognition(blob);
    }, 'image/jpeg', 0.8);
  };

  const startAutoCapture = () => {
    // Capture every 3 seconds using the separate window video
    captureIntervalRef.current = setInterval(() => {
      // Use the stored window reference
      if (cameraWindowRef.current && cameraWindowRef.current.document) {
        const video = cameraWindowRef.current.document.getElementById('cameraVideo');
        if (video && video.readyState >= 2) { // Video has enough data
          console.log('Auto-capturing from separate window...');
          captureImageFromVideo(video);
        }
      }
    }, 3000);
    
    // Initial capture after 2 seconds to allow video to load
    setTimeout(() => {
      if (cameraWindowRef.current && cameraWindowRef.current.document) {
        const video = cameraWindowRef.current.document.getElementById('cameraVideo');
        if (video && video.readyState >= 2) {
          console.log('Initial capture from separate window...');
          captureImageFromVideo(video);
        }
      }
    }, 2000);
  };

  // ONE-TIME face recognition trigger — deduplicated so only ONE restart is ever pending at a time.
  // Only cancels duplicate SCHEDULED restarts; does NOT check isRecognizingRef
  // (because this is called FROM INSIDE testFaceRecognition before the lock releases).
  const startContinuousFaceRecognition = (videoElement) => {
    // Cancel any already-scheduled restart timer (prevents N timers stacking up)
    if (recognitionRestartTimerRef.current) {
      clearTimeout(recognitionRestartTimerRef.current);
      recognitionRestartTimerRef.current = null;
    }

    recognitionRestartTimerRef.current = setTimeout(() => {
      recognitionRestartTimerRef.current = null;
      if (!cameraWindowRef.current || cameraWindowRef.current.closed) {
        return;
      }
      captureFaceForRecognition(videoElement);
    }, 500);
  };
  
  // NEW: Check continuously if face has moved away (no face for 2 seconds = auto-reset)
  // SIMPLIFIED: Just assume face is still there unless proven otherwise
  const startNoFaceDetectionCheck = () => {
    // Since we already recognized the face, we just wait for either:
    // 1. ID scan (handled by handleRFIDDetected)
    // 2. Timeout (5 seconds - handled by faceTimeoutRef)
    // 
    // The "no face for 2 seconds" check is now disabled to prevent 
    // continuous API calls that update analytics
    
    // If you want to re-enable it, you would need a simple face detection
    // API endpoint that doesn't do recognition or log anything
    console.log('Face presence monitoring: Relying on timeout mechanism');
  };
  
  const updateCameraStatus = (message, variant = 'default') => {
    if (!cameraWindowRef.current || cameraWindowRef.current.closed) return;
    
    const statusDiv = cameraWindowRef.current.document.querySelector('.status');
    if (statusDiv) {
      const classMap = {
        'default': 'status',
        'waiting': 'status waiting',
        'success': 'status success',
        'error': 'status error',
        'visitor': 'status visitor'   // amber / visitor mode styling
      };
      statusDiv.className = classMap[variant] || 'status';
      statusDiv.innerHTML = `<p>${message}</p>`;
    }
  };
  
  const captureFaceForRecognition = (videoElement) => {
    if (!videoElement) return;
    
    console.log('📸 Capturing face frame...');
    updateCameraStatus('Processing face...');
    
    // Create canvas to capture frame
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d');
    
    // OPTIMIZATION: Resize to 640x480 for faster processing
    const targetWidth = 640;
    const targetHeight = 480;
    canvas.width = targetWidth;
    canvas.height = targetHeight;
    
    // Draw video frame scaled down
    context.drawImage(videoElement, 0, 0, targetWidth, targetHeight);
    
    // Convert to blob and send for recognition
    // OPTIMIZATION: Reduced quality to 0.6 for faster upload
    canvas.toBlob(async (blob) => {
      if (blob) {
        await testFaceRecognition(blob);
      }
    }, 'image/jpeg', 0.6);
  };

  // Manual test functions removed - only RFID-triggered testing is used now
  const testFaceRecognition = async (imageBlob) => {
    // ── CONCURRENCY GUARD ──────────────────────────────────────
    // If a recognition request is already running, skip this one entirely.
    // This prevents dozens of parallel chains from building up over time.
    if (isRecognizingRef.current) {
      return;
    }
    isRecognizingRef.current = true;
    // ───────────────────────────────────────────────────────────

    setIsLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('image', imageBlob, 'capture.jpg');
      

      if (selectedUserId) {
      formData.append('id_no', selectedUserId);
      }

      const response = await fetch('http://localhost:8000/verify_face_first', {
        method: 'POST',
        body: formData,
      });

      const result = await response.json();
      
      if (result.status === 'SUCCESS' || result.user) {
        const userName = result.user ? result.user.full_name : 'User';
        updateCameraStatus(`Face recognized: ${userName} - Now tap your ID card!`, 'success');
        
        // Update last face detection time
        lastFaceTimeRef.current = Date.now();
        
        // Store the face recognition result temporarily (not in testResult yet)
        setRfidUser(null); // Clear any old RFID data
        // We'll store this in a temp variable or state
        window.faceRecognitionResult = result; // Temporary storage
        
        // Set face scanned indicator
        setFaceScanned(true);
        setScannedUserName(userName);
        
        // FLEXIBLE MODE: Auto-reset after 5 seconds if no ID is scanned
        // This allows the next person to scan their face if current person doesn't scan ID
        if (faceTimeoutRef.current) {
          clearTimeout(faceTimeoutRef.current);
        }
        faceTimeoutRef.current = setTimeout(() => {
          console.log('⏰ Face recognition timeout (5s) - resetting for next person');
          window.faceRecognitionResult = null;
          setFaceScanned(false);
          setScannedUserName('');
          updateCameraStatus('Ready for next person - Show your face to the camera');
          
          // Start face recognition again for next person
          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const video = cameraWindowRef.current.document.getElementById('cameraVideo');
            if (video) {
              startContinuousFaceRecognition(video);
            }
          }
        }, 2000); // 2 seconds timeout - fast scanning
        
        // NEW: Start checking if face moves away (no face detected for 2 seconds)
        startNoFaceDetectionCheck();
      } else if (result.status === 'FAIL_NO_FACE') {
        // Directly go to ready status, no intermediate error message
        // Note: Not a failed scan - just no face detected (not a security issue)
        updateCameraStatus('Ready for next person...');
        // Start new cycle immediately
        if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
          const video = cameraWindowRef.current.document.getElementById('cameraVideo');
          if (video) {
            startContinuousFaceRecognition(video);
          }
        }
      } else if (result.status === 'FAIL_MULTIPLE_FACES') {
        // Multiple faces detected - just show warning in camera status, no failed result card
        updateCameraStatus('Multiple faces detected - Only one person at a time please', 'error');
        // Start new cycle after 2 seconds
        setTimeout(() => {
          updateCameraStatus('Ready for next person...');
          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const video = cameraWindowRef.current.document.getElementById('cameraVideo');
            if (video) {
              startContinuousFaceRecognition(video);
            }
          }
        }, 2000);
      } else if (result.status === 'FAIL_FACE_NOT_RECOGNIZED') {
        updateCameraStatus('Face not recognized - Not in database', 'error');
        
        // Show failed result in the result area
        setTestResult({
          status: 'FAIL_FACE_NOT_RECOGNIZED',
          message: 'Face not recognized - Not registered in the database',
          isRFIDMode: false
        });
        
        // Refresh failed scans stats
        fetchCurrentStats();
        
        // Quick restart — the failed-scan card stays in the queue for the
        // full display window on its own, but the scanner resumes right away.
        setTimeout(() => {
          setTestResult(null);
          updateCameraStatus('Ready - Show your face to the camera');
          console.log('Cleared failed result - Ready for next scan');
          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const video = cameraWindowRef.current.document.getElementById('cameraVideo');
            if (video) {
              startContinuousFaceRecognition(video);
            }
          }
        }, SCAN_RESTART_DELAY_MS);
      } else if (result.status === 'FAIL_SPOOFING_DETECTED') {
        // IMPORTANT: During continuous scanning, liveness failures are often false positives
        // (bad lighting, motion blur, etc.) - DON'T show error card, just silently retry
        // Only log spoofing if it's a confirmed identity attempt (with ID scan)
        updateCameraStatus('Scanning... Show your face clearly');
        
        // DON'T set testResult - no error card for liveness check during scanning
        // Just continue scanning for next frame
        if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
          const video = cameraWindowRef.current.document.getElementById('cameraVideo');
          if (video) {
            startContinuousFaceRecognition(video);
          }
        }
      } else if (result.status === 'FAIL_PHONE_DETECTED') {
        // ── PHONE / SCREEN DETECTED ─────────────────────────────────────────
        // Show a clear warning in the camera status AND push an error card
        updateCameraStatus('Phone / screen detected — please put it down and try again', 'error');
        
        // Show phone-detected card in the queue for 5 seconds
        setTestResult({
          status: 'FAIL_PHONE_DETECTED',
          message: 'Phone or screen detected in frame',
          failure_reason: result.failure_reason || 'Screen spoofing attempt',
          isRFIDMode: false,
          full_name: 'Unknown',
          id_no: 'N/A',
          department: 'N/A',
          image_path: null,
          log_time: new Date().toLocaleTimeString(),
        });
        
        // Quick restart — phone-detected card stays in the queue on its own.
        setTimeout(() => {
          setTestResult(null);
          updateCameraStatus('Ready - Show your face to the camera');
          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const video = cameraWindowRef.current.document.getElementById('cameraVideo');
            if (video) startContinuousFaceRecognition(video);
          }
        }, SCAN_RESTART_DELAY_MS);
      } else {
        // Unknown status - silently retry
        updateCameraStatus('Ready - Show your face to the camera');
        if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
          const video = cameraWindowRef.current.document.getElementById('cameraVideo');
          if (video) {
            startContinuousFaceRecognition(video);
          }
        }
      }
      
      // Refresh stats only for actual failed scans (face not in database)
      // NOT for detection failures (no face, liveness, quality issues) during continuous scanning
      if (result.status === 'FAIL_FACE_NOT_RECOGNIZED') {
        fetchCurrentStats();
      }
      
      // Don't set testResult here - it will be set after ID scan confirmation
    } catch (err) {
      setError('Error testing face recognition');
      updateCameraStatus('Error processing face - Please try again', 'error');
      console.error('Recognition error:', err);
    } finally {
      setIsLoading(false);
      // Always release the lock so the next recognition can run
      isRecognizingRef.current = false;
    }
  };

  const formatTestResultForRecognitionResult = () => {
    if (!testResult) return null;

    // Handle RFID results - format them properly
    if (testResult.isRFIDMode) {
      const currentTime = new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});

      // ── UNAUTHORIZED / UNKNOWN CARD ─────────────────────────────────
      // Card UID isn't registered at all — show the tapped UID clearly.
      if (testResult.status === 'UNAUTHORIZED_ID') {
        const tappedId = testResult.scanned_id || testResult.rfid_uid || 'Unknown';
        return {
          full_name: 'UNAUTHORIZED',
          id_no: tappedId,
          department: 'ID NOT REGISTERED',
          image_path: '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
          log_time: currentTime,
          isRFIDMode: true,
          rfid_uid: tappedId,
        };
      }

      // ── MISMATCH (face + registered card don't match) ───────────────
      // Prefer showing the tapped card's identity, not the recognized face.
      if (testResult.status === 'MISMATCH_WARNING' || testResult.status === 'MISMATCH') {
        const source = testResult.scanned_user || testResult.user || {};
        const tappedId = testResult.scanned_id || source.id_no || testResult.rfid_uid || 'Unknown';
        return {
          full_name: source.full_name || 'UNAUTHORIZED',
          id_no: tappedId,
          department: source.department || 'ID / FACE MISMATCH',
          image_path: source.image_path || '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
          log_time: currentTime,
          isRFIDMode: true,
          rfid_uid: testResult.rfid_uid || tappedId,
        };
      }

      // ── Regular RFID success / attendance flow ──────────────────────
      const userData = testResult.user || testResult;
      const attendanceData = testResult.attendance || {};

      return {
        full_name: userData.full_name || testResult.full_name || 'Unknown',
        id_no: userData.id_no || testResult.id_no || 'Unknown',
        department: userData.department || testResult.department || 'Unknown',
        image_path: userData.image_path || testResult.image_path || '/static/images/placeholder.jpg',
        status: attendanceData.action || testResult.status || 'TIME IN',
        log_time: attendanceData.time || testResult.log_time || currentTime,
        failure_reason: testResult.failure_reason || null,
        id_verified: testResult.id_verified,
        isRFIDMode: true,
        rfid_uid: testResult.rfid_uid,
      };
    }

    switch (testResult.status) {
      case 'SUCCESS':
        // Add safety check for user object
        if (!testResult.user) {
          console.error('❌ testResult.user is undefined in SUCCESS case');
          return {
            full_name: 'ERROR',
            id_no: 'UNKNOWN',
            department: 'DATA ERROR',
            image_path: '/static/images/urioslogo.jpg',
            status: 'FAILED',
            failure_reason: 'User data missing',
            log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
          };
        }
        return {
          full_name: testResult.user.full_name,
          id_no: testResult.user.id_no,
          department: testResult.user.department,
          image_path: testResult.user.image_path,
          status: testResult.attendance?.action || 'TIME IN',
          log_time: testResult.attendance?.time || new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'}),
          id_verified: testResult.id_verified
        };
      case 'UNAUTHORIZED_ID': {
        const tappedId = testResult.scanned_id || testResult.rfid_uid || 'Unknown';
        return {
          full_name: 'UNAUTHORIZED',
          id_no: tappedId,
          department: 'ID NOT REGISTERED',
          image_path: '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
      }
      case 'MISMATCH_WARNING': {
        // Always show the TAPPED id (scanned_user / scanned_id), not the
        // recognized face — this is what the operator actually needs to see.
        const source = testResult.scanned_user || testResult.user || {};
        const tappedId = testResult.scanned_id || source.id_no || testResult.rfid_uid || 'Unknown';
        return {
          full_name: source.full_name || 'UNAUTHORIZED',
          id_no: tappedId,
          department: source.department || 'ID / FACE MISMATCH',
          image_path: source.image_path || '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
      }
      case 'MISMATCH': {
        const source = testResult.scanned_user || testResult.user || {};
        const tappedId = testResult.scanned_id || source.id_no || testResult.rfid_uid || 'Unknown';
        return {
          full_name: source.full_name || 'UNAUTHORIZED',
          id_no: tappedId,
          department: source.department || 'ID / FACE MISMATCH',
          image_path: source.image_path || '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: `The ID is unauthorized or unmatch — ID Used: ${tappedId}`,
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
      }
      case 'FAIL_FACE_NOT_RECOGNIZED':
        // New status from face-first verification
        return {
          full_name: 'UNREGISTERED',
          id_no: 'NOT IN DATABASE',
          department: 'ACCESS DENIED',
          image_path: '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: 'Face Not Recognized',
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
      case 'FAIL_NO_FACE':
        return {
          full_name: 'NO FACE',
          id_no: 'NOT DETECTED',
          department: 'SHOW YOUR FACE',
          image_path: '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: 'No Face Detected',
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
      case 'FAIL_ID_NOT_FOUND':
        return {
          full_name: 'UNKNOWN ID',
          id_no: 'NOT REGISTERED',
          department: 'ACCESS DENIED',
          image_path: '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: 'ID Not Found',
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
      case 'FAIL_SPOOFING_DETECTED':
        return {
          full_name: 'SPOOFING ATTEMPT',
          id_no: 'FAKE FACE DETECTED',
          department: 'ACCESS DENIED',
          image_path: '/static/images/urioslogo.jpg',
          status: 'FAILED',
          failure_reason: 'Spoofing Detected',
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
      default:
        return {
          full_name: 'Unknown',
          id_no: 'Unknown',
          department: 'Unknown Status',
          image_path: '/static/images/urioslogo.jpg',
          status: testResult.status,
          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})
        };
    }
  };

  // --- Result Queue: Show last 3 scan results as cards ---
  // Tracks the timestamp of the last time each person was pushed to the queue.
  // Used to deduplicate cards when two data paths (testResult + recognition prop)
  // both fire for the same scan event.
  const lastQueuedTimeRef = useRef({});

  const addToResultQueue = (result) => {
    if (!result || !result.full_name) return;

    // ── DEDUPLICATION ────────────────────────────────────────────────────────
    // If the same person (by full_name) was already added in the last 6 seconds,
    // skip — this prevents the double-card that occurs when both:
    //   • testResult useEffect (frontend RFID flow) AND
    //   • recognition prop useEffect (backend WebSocket broadcast)
    // fire for the same tap.
    // Deduplicate on full_name only — the two code paths (testResult useEffect
    // and recognition prop useEffect) format the status field differently, so
    // keying on status would always miss.  Within a 6-second window the same
    // person cannot produce two separate cards.
    const key = result.full_name || 'unknown';
    const now = Date.now();
    if (lastQueuedTimeRef.current[key] && (now - lastQueuedTimeRef.current[key]) < 6000) {
      console.log(`[Queue] Dedup skipped duplicate card for "${result.full_name}"`);
      return;
    }
    lastQueuedTimeRef.current[key] = now;
    // ────────────────────────────────────────────────────────────────────────

    const id = now + Math.random();
    setResultQueue(prev => {
      const updated = [...prev, { ...result, _queueId: id }];
      return updated.slice(-3); // Keep only last 3
    });
    // Auto-remove this entry after the scan-display window (shared constant
    // so every code path keeps results visible for the same duration).
    resultQueueTimersRef.current[id] = setTimeout(() => {
      setResultQueue(prev => prev.filter(r => r._queueId !== id));
      delete resultQueueTimersRef.current[id];
    }, SCAN_RESULT_DISPLAY_MS);

    // Tell the Recent Logs panel to refetch so the new entry appears
    // near-instantly (without waiting for the 5s poll).
    setLogsRefreshKey(k => k + 1);
  };

  // ── VISITOR MODE EFFECT ─────────────────────────────────────────────────
  // When the backend broadcasts visitor_mode=true, auto-capture a visitor
  // frame 3 seconds later (gives visitor time to look at the camera).
  useEffect(() => {
    if (!visitorMode || !visitorMode.active) {
      // Mode was deactivated — cancel any pending capture
      if (visitorCaptureTimerRef.current) {
        clearTimeout(visitorCaptureTimerRef.current);
        visitorCaptureTimerRef.current = null;
      }
      setVisitorCapturing(false);
      return;
    }

    // Visitor mode just activated
    setVisitorCapturing(true);
    updateCameraStatus(
      `VISITOR MODE — ${visitorMode.guard_name || 'Security Guard'} — Visitor, please look at the camera`,
      'visitor'
    );

    // Show overlay in the camera popup window if it's open
    if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
      const overlay = cameraWindowRef.current.document.getElementById('visitor-mode-overlay');
      if (overlay) overlay.style.display = 'flex';
    }

    // Auto-capture after 3 seconds
    visitorCaptureTimerRef.current = setTimeout(() => {
      visitorCaptureTimerRef.current = null;
      captureVisitorFace();
    }, 3000);

    return () => {
      if (visitorCaptureTimerRef.current) {
        clearTimeout(visitorCaptureTimerRef.current);
        visitorCaptureTimerRef.current = null;
      }
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visitorMode]);

  // Capture visitor's face and register them
  const captureVisitorFace = async () => {
    if (!cameraWindowRef.current || cameraWindowRef.current.closed) {
      console.warn('Camera window closed — cannot capture visitor face');
      setVisitorCapturing(false);
      return;
    }
    try {
      const videoEl = cameraWindowRef.current.document.getElementById('cameraVideo');
      const canvasEl = cameraWindowRef.current.document.getElementById('visitorCanvas');
      if (!videoEl || !canvasEl) {
        console.warn('Video or canvas not found in camera window');
        setVisitorCapturing(false);
        return;
      }

      // Draw current frame to canvas
      const ctx = canvasEl.getContext('2d');
      canvasEl.width  = videoEl.videoWidth  || 640;
      canvasEl.height = videoEl.videoHeight || 480;
      ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);

      canvasEl.toBlob(async (blob) => {
        if (!blob) { setVisitorCapturing(false); return; }
        try {
          updateCameraStatus('Registering visitor...', 'visitor');
          const formData = new FormData();
          formData.append('image', blob, 'visitor_face.jpg');
          if (visitorMode && visitorMode.guard_rfid) {
            formData.append('guard_rfid', visitorMode.guard_rfid);
          }

          const resp = await fetch('http://localhost:8000/visitors/register', {
            method: 'POST',
            body: formData,
          });
          const data = await resp.json();
          if (data.success) {
            console.log(`Visitor #${data.visitor_number} registered by ${data.guard_name}`);
            updateCameraStatus(`Visitor #${data.visitor_number} registered! Ready for next person.`, 'success');
          } else {
            updateCameraStatus('Visitor registration failed — please try again', 'error');
          }
        } catch (err) {
          console.error('Visitor registration error:', err);
          updateCameraStatus('Visitor registration error — please try again', 'error');
        } finally {
          setVisitorCapturing(false);
          // Hide visitor overlay
          if (cameraWindowRef.current && !cameraWindowRef.current.closed) {
            const overlay = cameraWindowRef.current.document.getElementById('visitor-mode-overlay');
            if (overlay) overlay.style.display = 'none';
          }
          // Restart normal face recognition
          const videoEl2 = cameraWindowRef.current &&
                           !cameraWindowRef.current.closed &&
                           cameraWindowRef.current.document.getElementById('cameraVideo');
          if (videoEl2) startContinuousFaceRecognition(videoEl2);
        }
      }, 'image/jpeg', 0.9);
    } catch (err) {
      console.error('Visitor capture error:', err);
      setVisitorCapturing(false);
    }
  };
  // ────────────────────────────────────────────────────────────────────────

  // Watch testResult changes and push to queue.
  // We store testResult in a ref so the effect always reads the freshest value
  // (avoids stale closure from re-renders happening between state sets).
  const prevTestResultRef = useRef(null);
  const latestTestResultRef = useRef(null);
  latestTestResultRef.current = testResult;

  useEffect(() => {
    const current = latestTestResultRef.current;
    if (current && current !== prevTestResultRef.current) {
      // formatTestResultForRecognitionResult reads from the live closure,
      // which is safe here since the effect runs synchronously after the render
      // that produced the new testResult value.
      const formatted = formatTestResultForRecognitionResult();
      if (formatted) addToResultQueue(formatted);
    }
    prevTestResultRef.current = current;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [testResult]);

  // Watch recognition prop (WebSocket) and push to queue
  const prevRecognitionRef = useRef(null);
  useEffect(() => {
    if (recognition && recognition !== prevRecognitionRef.current) {
      addToResultQueue(recognition);
    }
    prevRecognitionRef.current = recognition;
  }, [recognition]);

  // Cleanup queue timers on unmount
  useEffect(() => {
    return () => {
      Object.values(resultQueueTimersRef.current).forEach(clearTimeout);
    };
  }, []);

  const onExport = async (exportType = 'both') => {
    console.log(`Export button clicked! Type: ${exportType}`);
    try {
      let endpoint = 'http://localhost:8000/export/csv';
      let filename = `complete_audit_log_${new Date().toISOString().slice(0, 10)}.csv`;

      if (exportType === 'attendance') {
        endpoint = 'http://localhost:8000/export/attendance';
        filename = `attendance_logs_${new Date().toISOString().slice(0, 10)}.csv`;
      } else if (exportType === 'failed-scans') {
        endpoint = 'http://localhost:8000/export/failed-scans';
        filename = `failed_scans_${new Date().toISOString().slice(0, 10)}.csv`;
      }

      const response = await fetch(endpoint);
      if (!response.ok) throw new Error(`Server responded with status: ${response.status}`);

      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.style.display = 'none';
      a.href = url;
      a.setAttribute('download', filename);
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
    } catch (error) {
      console.error("Failed to download the file:", error);
      alert("Error: Could not download the audit log.");
      throw error; // Re-throw for modal to handle
    }
  };

  const handleExportClick = () => {
    setShowExportModal(true);
  };

  const handleCloseExportModal = () => {
    setShowExportModal(false);
  };

  const handleAuditRetention = () => {
    setShowAuditRetentionModal(true);
  };

  const handleCloseAuditRetentionModal = () => {
    setShowAuditRetentionModal(false);
  };

  return (
    <div
      className={`main-content ${liveCameraOpen ? 'main-content-split' : ''}`}
    >
      {/*
        Left half of the split view — only rendered when the user toggles
        the live camera on. When closed, the dashboard spans the full width
        just like before (no layout change).
      */}
      {liveCameraOpen && (
        <div className="dashboard-camera-pane">
          <LiveCameraPanel
            open={liveCameraOpen}
            onClose={() => setLiveCameraOpen(false)}
          />
        </div>
      )}

      {/* Right half — the regular dashboard content */}
      <div className="dashboard-content-pane">
       <div className="analytics-header">
        <div className="analytics-header-top">
          <h1>ANALYTICS</h1>
          <div className="actions">
            <button className="icon-btn" onClick={openRegisterModal} title="Register New User"><i className="fas fa-user-plus"></i></button>
            <RFIDScanner 
              onRFIDDetected={handleRFIDDetected}
              onError={handleRFIDError}
              onStartScanning={handleStartRFIDScanning}
              onStopScanning={handleStopRFIDScanning}
            />

            <button
              className={`icon-btn ${liveCameraOpen ? 'icon-btn-active' : ''}`}
              onClick={toggleLiveCamera}
              title={liveCameraOpen ? 'Hide live camera panel' : 'Show live camera panel'}
              aria-pressed={liveCameraOpen}
            >
              <i className={`fas ${liveCameraOpen ? 'fa-video-slash' : 'fa-video'}`}></i>
            </button>

            <button className="icon-btn" onClick={handleAuditRetention} title="View 30-Day Audit Retention">
              <i className="fas fa-clock"></i>
            </button>
            
            <button className="icon-btn" onClick={handleExportClick} title="Export Audit Log">
              <i className="fas fa-file-export"></i>
            </button>
          </div>
        </div>
        <div className="timestamp-wrapper">
          <i className="fas fa-calendar-alt"></i>
          <span>{dateTime}</span>
        </div>
      </div>


      {/* Error Display */}
      {error && (
        <div className="error-message">
          <p>❌ {error}</p>
        </div>
      )}


      {/*
        Stat cards:
          TOTAL ENTRIES           → count of successful TIME IN records today
          TOTAL EXIT              → count of successful TIME OUT records today
          TOTAL STUDENTS ENTERED  → TIME IN records today for role=student
          TOTAL STAFFS ENTERED    → TIME IN records today for role=staff
          FAILED SCANS            → failed scan attempts today
          TOTAL LOGS              → all successful attendance today (IN + OUT)

        Clicking a card filters the Recent Logs list below. Clicking the
        active card again falls back to "Total Logs".
      */}
      <div className="stat-cards">
        <StatCard
          icon="fa-sign-in-alt"
          title="TOTAL ENTRIES"
          value={localStats?.total_entries ?? 0}
          type="total"
          filterKey="entries"
          active={selectedFilter === 'entries'}
          onClick={handleFilterSelect}
        />

        <StatCard
          icon="fa-sign-out-alt"
          title="TOTAL EXIT"
          value={localStats?.total_exit ?? 0}
          type="exit"
          filterKey="exit"
          active={selectedFilter === 'exit'}
          onClick={handleFilterSelect}
        />

        <StatCard
          icon="fa-user-graduate"
          title="TOTAL STUDENTS ENTERED"
          value={localStats?.students_entered ?? 0}
          type="students"
          filterKey="students"
          active={selectedFilter === 'students'}
          onClick={handleFilterSelect}
        />

        <StatCard
          icon="fa-users"
          title="TOTAL STAFFS ENTERED"
          value={localStats?.staff_entered ?? 0}
          type="staff"
          filterKey="staff"
          active={selectedFilter === 'staff'}
          onClick={handleFilterSelect}
        />

        <StatCard
          icon="fa-times-circle"
          title="FAILED SCANS"
          value={localStats?.failed_scans ?? 0}
          type="failed"
          filterKey="failed"
          active={selectedFilter === 'failed'}
          onClick={handleFilterSelect}
        />

        <StatCard
          icon="fa-clipboard-list"
          title="TOTAL LOGS"
          value={localStats?.total_logs ?? 0}
          type="logs"
          filterKey="logs"
          active={selectedFilter === 'logs'}
          onClick={handleFilterSelect}
        />
      </div>

      <div className="result-section">
        <div className="result-area">
          {/*
            Compact status pill — shown ONLY while a recognition card is
            on screen (the big centered `.waiting-for-scan` panel is
            hidden in that case, so there's never a duplicate indicator).

            Because scanning is now continuous (non-blocking), the pill
            reflects the LIVE state of the next scan cycle while the
            previous user's card still lingers:

              • idle            → "Ready — scan next user"  (spinning icon)
              • face detected   → "Face scanned — ready for ID tap"
                                  (with the next user's name if available)

            This way, users walking up behind someone whose card is still
            on screen still get clear, immediate feedback from the pill.
          */}
          {resultQueue.length > 0 && (() => {
            // `faceScanned && !testResult` means: a new face has been
            // recognized for the next user and we're waiting for their
            // ID tap. `testResult` is cleared within SCAN_RESTART_DELAY_MS
            // after the previous cycle, so this branch is reachable even
            // while an older card is still visible.
            const pillState =
              faceScanned && !testResult ? 'scanned' : 'ready';

            return (
              <div
                className={`scan-status-pill is-${pillState}`}
                role="status"
                aria-live="polite"
                data-state={pillState}
              >
                <span className="scan-status-pill-icon" aria-hidden="true">
                  {pillState === 'scanned' ? (
                    <i className="fas fa-check" />
                  ) : (
                    <i className="fas fa-sync-alt scan-status-pill-spin" />
                  )}
                </span>
                <span className="scan-status-pill-text">
                  {pillState === 'scanned' ? (
                    <>
                      <strong>Face scanned — ready for ID tap</strong>
                      <span className="scan-status-pill-sub">
                        {' '}
                        {scannedUserName
                          ? `— ${scannedUserName}, please tap your ID`
                          : '— please tap your ID card'}
                      </span>
                    </>
                  ) : (
                    <>
                      <strong>Ready — scan next user</strong>
                      <span className="scan-status-pill-sub">
                        {' '}— show your face to the camera
                      </span>
                    </>
                  )}
                </span>
              </div>
            );
          })()}

          {resultQueue.length > 0 ? (
            <div className="result-queue">
              {resultQueue.map((item) => (
                <div key={item._queueId} className="result-queue-item">
                  <RecognitionResult recognition={item} />
                </div>
              ))}
            </div>
          ) : (
            // ── Single centered scan-status panel ────────────────────────
            // One source of truth. `scanPanelState` is derived from the
            // shared face/testResult state so every code path updates this
            // same panel — no more floating side notifications.
            //   'ready'   → face successfully scanned, waiting for ID tap
            //   'waiting' → idle, nothing detected yet
            (() => {
              const scanPanelState =
                faceScanned && !testResult ? 'ready' : 'waiting';

              return (
                <div
                  className={`waiting-for-scan is-${scanPanelState}`}
                  role="status"
                  aria-live="polite"
                  data-state={scanPanelState}
                >
                  <div className="waiting-icon" aria-hidden="true">
                    {scanPanelState === 'ready' && (
                      <i className="fas fa-check" />
                    )}
                  </div>

                  <p className="waiting-title">
                    {scanPanelState === 'ready'
                      ? 'Face scanned. Ready for ID tap.'
                      : 'Waiting for the scan result...'}
                  </p>

                  <p className="waiting-subtitle">
                    {scanPanelState === 'ready'
                      ? scannedUserName
                        ? `${scannedUserName} — please tap your ID card`
                        : 'Please tap your ID card to continue'
                      : 'Show your face to the camera'}
                  </p>

                  <div className="waiting-bar" aria-hidden="true" />
                </div>
              );
            })()
          )}
        </div>
      </div>

      {/* Recent / Live Logs — latest activity with hover face preview */}
      <RecentLogs refreshTrigger={logsRefreshKey} filter={selectedFilter} />

      {/* Audit Retention Modal */}
      <AuditRetentionModal 
        isOpen={showAuditRetentionModal}
        onClose={handleCloseAuditRetentionModal}
      />
      
      {/* Export Modal */}
      <ExportModal 
        isOpen={showExportModal}
        onClose={handleCloseExportModal}
        onExport={onExport}
      />
      
      {/* Registration Success Notification */}
      {showRegistrationSuccess && (
        <div className="login-success-notification">
          <i className="fas fa-check-circle"></i>
          <span>User registered successfully!</span>
        </div>
      )}

      {registerModalOpen && (
        <div className="modal-backdrop">
          <div className="modal register-modal">
            <h2>Register New User</h2>
            <form onSubmit={submitRegisterForm}>
              <label>Name:<input name="full_name" value={registerForm.full_name} onChange={handleRegisterInput} autoFocus /></label>
              <label>ID Number:<input name="id_no" value={registerForm.id_no} readOnly style={{backgroundColor: '#f8f9fa', color: '#6c757d'}} /></label>
              <label>Department:
                <select name="department" value={registerForm.department} onChange={handleRegisterInput}>
                  <option value="">Select Department</option>
                  {departments.length > 0 ? departments.map(dept => (
                    <option key={dept.id} value={dept.name}>{dept.name}</option>
                  )) : <option disabled>Loading departments...</option>}
                </select>
              </label>
              <label>Role:<select name="role" value={registerForm.role} onChange={handleRegisterInput}>
                <option value="student">Student</option>
                <option value="staff">Staff</option>
              </select></label>
              <div className="form-full-width">
                <label>
                  Photo:
                  <input type="file" accept="image/*" onChange={handleImageUpload} style={{marginTop: '5px'}} />
                  {imagePreview && (
                    <div className="image-preview-container">
                      <img src={imagePreview} alt="Preview" />
                      <button type="button" onClick={removeImage} className="remove-image-btn">Remove</button>
                    </div>
                  )}
                </label>
              </div>
              <div className="form-full-width">
                <label>
                  RFID Card:
                  {registerForm.rfid_uid ? (
                    <span className="rfid-uid">{registerForm.rfid_uid}</span>
                  ) : (
                    <button type="button" onClick={handleStartRFIDRegistration} disabled={rfidRegisterListening}>{rfidRegisterListening ? 'Listening for card...' : 'Assign RFID Card'}</button>
                  )}
                </label>
              </div>
              
              {/* Error message with fixed height to prevent layout shift */}
              <div className="error-message" style={{visibility: registerError ? 'visible' : 'hidden'}}>
                {registerError || 'Placeholder'}
              </div>
              
              <div style={{display:'flex', gap:'10px', marginTop:8}}>
                <button type="submit" className="btn btn-primary">Register</button>
                <button type="button" className="btn btn-secondary" onClick={closeRegisterModal}>Cancel</button>
              </div>
            </form>
          </div>
        </div>
      )}
      </div>
    </div>
  );
}

export default AnalyticsDashboard;