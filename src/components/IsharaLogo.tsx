import React from 'react';

interface IsharaLogoProps {
  size?: number;
  className?: string;
}

export const IsharaLogo: React.FC<IsharaLogoProps> = ({ size = 34, className = '' }) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 48 48"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="isharaGrad" x1="4" y1="4" x2="44" y2="44" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#6366F1" />
          <stop offset="55%" stopColor="#8B5CF6" />
          <stop offset="100%" stopColor="#38BDF8" />
        </linearGradient>
      </defs>
      <rect x="2" y="2" width="44" height="44" rx="11" fill="#0D1424" stroke="url(#isharaGrad)" strokeWidth="2" />
      {/* Communication / AI signal arcs */}
      <path
        d="M32.5 11.5C35.8 14.2 37.8 18.2 37.8 22.8"
        stroke="#38BDF8"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M35.5 8.5C39.8 12.1 42.2 17.2 42.2 22.8"
        stroke="#8B5CF6"
        strokeWidth="1.75"
        strokeLinecap="round"
        opacity="0.7"
      />
      {/* Stylized signing hand silhouette + AI landmark nodes */}
      <path
        d="M17.5 34.5V22.5M21.5 32.5V16.5M25.5 32.5V18.5M29.5 33.5V22.5M17.5 29.5L13.5 25.5C12.7 24.7 12.7 23.4 13.5 22.6C14.3 21.8 15.6 21.8 16.4 22.6L17.5 23.7"
        stroke="url(#isharaGrad)"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M17.5 34.5C17.5 37.2 20.1 39 23.5 39C27.2 39 29.5 36.8 29.5 33.5"
        stroke="url(#isharaGrad)"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      {/* Landmark keypoint nodes */}
      <circle cx="21.5" cy="15.5" r="2" fill="#38BDF8" />
      <circle cx="25.5" cy="17.5" r="2" fill="#A78BFA" />
      <circle cx="29.5" cy="21.5" r="1.8" fill="#818CF8" />
      <circle cx="17.5" cy="21.5" r="1.8" fill="#818CF8" />
    </svg>
  );
};
