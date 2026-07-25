import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';

export async function loadConfig({ configPath, constantsPath }) {
  if (!configPath) throw new Error('configPath is required');
  if (!constantsPath) throw new Error('constantsPath is required');

  const cfgRaw = fs.readFileSync(configPath, 'utf-8');
  const trainConfig = JSON.parse(cfgRaw);

  const constantsUrl = pathToFileURL(path.resolve(constantsPath)).href;
  const constants = await import(constantsUrl);

  return { trainConfig, constants };
}
