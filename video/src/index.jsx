import React from 'react';
import {registerRoot, Composition} from 'remotion';
import {Explainer, TOTAL} from './Explainer.jsx';

const Root = () => (
  <Composition id="Explainer" component={Explainer} fps={30} width={1920} height={1080} durationInFrames={TOTAL} />
);
registerRoot(Root);
